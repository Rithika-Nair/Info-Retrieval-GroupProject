"""
Tests the ReAct loop, action parsing and answer extraction WITHOUT a GPU, a
vLLM server or a retrieval index.

A scripted fake generator returns canned model outputs in order, so every
branch of the repo's ReAct_Model.inference() can be driven deterministically.

Run:  python test_react_mock.py
"""

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from react_vllm import (RetrieverAdapter, build_react_agent, make_args,
                        summarise_trajectory)
from vllm_generator import minimal_stop_sequences


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------

class ScriptedGenerator:
    """
    Returns the next scripted string on each generate() call.

    Signature matches LLMGenerator_hf_local / LLMGenerator_vllm, including the
    positional `stopping_criteria` that ReAct passes.
    """

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.tokenizer = None

    def generate(self, messages, stopping_criteria=None, max_new_tokens=1024,
                 do_sample=True, temperature=0.7):
        self.calls.append({
            "prompt": messages[-1]["content"],
            "stop": list(stopping_criteria) if stopping_criteria else [],
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        })
        text = self.script.pop(0) if self.script else ""
        return text, None


FAKE_CORPUS = [
    {"doc_id": "100-0001", "score": 9.1, "title": "Tsai Ing-wen",
     "text": "Tsai Ing-wen was born in 1956. She chaired the Democratic "
             "Progressive Party. She is female."},
    {"doc_id": "200-0002", "score": 7.4, "title": "Su Tseng-chang",
     "text": "Su Tseng-chang was born in 1947. He chaired the party twice."},
    {"doc_id": "300-0003", "score": 5.2, "title": "Yao Chia-wen",
     "text": "Yao Chia-wen was born in 1938 and chaired the party."},
]


def fake_retrieve(query, top_k=10, method=None):
    return FAKE_CORPUS[:top_k]


def make_agent(script, max_iter=20, retrieval_topk=3):
    gen = ScriptedGenerator(script)
    ret = RetrieverAdapter(fake_retrieve, default_num=10)
    args = make_args(max_iter=max_iter, retrieval_topk=retrieval_topk,
                     retrieval_eval_ks=(3, 10))
    return build_react_agent(gen, ret, args), gen, ret


# ---------------------------------------------------------------------------
# Tiny assertion helpers
# ---------------------------------------------------------------------------

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"  PASS  {name}")
    except Exception as exc:
        RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"  FAIL  {name}")
        print("        " + traceback.format_exc().strip().replace("\n", "\n        "))


def eq(got, want, label=""):
    assert got == want, f"{label} expected {want!r}, got {got!r}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def t_happy_path():
    """Search, then Finish. The normal trajectory."""
    agent, gen, ret = make_agent([
        "I should look up the party chairs.\nAction 1: Search[DPP chairpersons]",
        "Tsai Ing-wen is the only female chair born after Yao Chia-wen.\n"
        "Action 2: Finish[1]",
    ])
    path, answer = agent.inference("How many female DPP chairs?")

    eq(answer, "1", "answer")
    eq(path[0]["action_type"], "search", "step 1 action")
    eq(path[0]["search_query"], "DPP chairpersons", "search query")
    eq(len(path[0]["docs"]), 3, "passages shown to the LLM")
    eq(path[-1]["prediction"], "1", "prediction in trajectory")
    eq(len(ret.call_log), 1, "retriever calls")
    # retrieval_eval_ks max is 10, so the agent asks for 10 and shows topk=3
    eq(ret.call_log[0]["k"], 10, "retrieval depth requested")


def t_lookup_branch():
    """Lookup reads sentences out of the passages from the last Search."""
    agent, gen, ret = make_agent([
        "Search first.\nAction 1: Search[DPP chairpersons]",
        "I need the birth year.\nAction 2: Lookup[born in 1956]",
        "Found it.\nAction 3: Finish[1]",
    ])
    path, answer = agent.inference("Which chair was born in 1956?")

    eq(answer, "1", "answer")
    eq(path[1]["action_type"], "lookup", "step 2 action")
    assert "1956" in path[1]["observation"], \
        f"lookup observation missing keyword: {path[1]['observation']!r}"
    assert path[1]["observation"].startswith("(Result 1 /"), \
        f"lookup should be numbered: {path[1]['observation']!r}"


def t_lookup_miss():
    """Lookup for an absent keyword must not crash."""
    agent, gen, ret = make_agent([
        "Search.\nAction 1: Search[DPP chairpersons]",
        "Look.\nAction 2: Lookup[zzzz_not_present]",
        "Give up.\nAction 3: Finish[0]",
    ])
    path, answer = agent.inference("q")
    eq(answer, "0", "answer")
    eq(path[1]["action_type"], "lookup", "action type")


def t_invalid_action():
    """A thought with no bracketed action yields the Invalid action observation."""
    agent, gen, ret = make_agent([
        "I think I should search.\nAction 1: SearchDPP chairpersons",
        "Now properly.\nAction 2: Search[DPP chairpersons]",
        "Done.\nAction 3: Finish[2]",
    ])
    path, answer = agent.inference("q")

    eq(answer, "2", "answer")
    # The malformed step is skipped entirely: ReAct only appends a trajectory
    # entry for search / lookup / finish, so the first recorded step is the
    # valid Search from generation 2.
    eq(path[0]["action_type"], "search", "first recorded step")


def t_retry_branch_when_action_missing():
    """
    When the first generation has no 'Action N:', ReAct re-prompts for just the
    action. Two generator calls for one step.
    """
    agent, gen, ret = make_agent([
        "I should search for the party chairs.",          # no "Action 1:"
        " Search[DPP chairpersons]",                      # the retry
        "Done.\nAction 2: Finish[7]",
    ])
    path, answer = agent.inference("q")

    eq(answer, "7", "answer")
    eq(path[0]["action_type"], "search", "step 1 action")
    assert gen.calls[1]["prompt"].rstrip().endswith("Action 1:"), \
        f"retry prompt should ask for the action: {gen.calls[1]['prompt'][-40:]!r}"


def t_forced_finish_keeps_last_character():
    """
    The agent never emits Finish, so ReAct force-generates 'Finish[' and then
    does pred_answer = output_text[:-1].

    That slice assumes the closing ']' is still in the generated text, which is
    true for HuggingFace StoppingCriteria and for vLLM ONLY with
    include_stop_str_in_output=True. This test pins that contract: the script
    returns '42]' and the answer must be '42', not '4'.
    """
    agent, gen, ret = make_agent([
        "Think.\nAction 1: Search[a]",
        "Think.\nAction 2: Search[b]",
        "42]",            # the forced Finish[ continuation, stop string kept
    ], max_iter=2)
    path, answer = agent.inference("q")

    eq(answer, "42", "forced answer")
    assert gen.calls[-1]["prompt"].rstrip().endswith("Finish["), \
        f"last prompt should end with 'Finish[': {gen.calls[-1]['prompt'][-30:]!r}"
    eq(gen.calls[-1]["max_new_tokens"], 32, "forced-finish token budget")


def t_forced_finish_without_stop_string_is_wrong():
    """
    Documents the failure mode if include_stop_str_in_output is left off: the
    model text is '42' with no ']' and [:-1] silently eats a digit.
    """
    agent, gen, ret = make_agent([
        "Think.\nAction 1: Search[a]",
        "Think.\nAction 2: Search[b]",
        "42",             # stop string stripped by the server
    ], max_iter=2)
    path, answer = agent.inference("q")
    eq(answer, "4", "truncated answer (this is why the flag matters)")


def t_max_iter_respected():
    """The loop stops at max_iter even if the agent keeps searching."""
    agent, gen, ret = make_agent(
        ["Think.\nAction %d: Search[q%d]" % (i, i) for i in range(1, 4)]
        + ["5]"], max_iter=3)
    path, answer = agent.inference("q")

    searches = [s for s in path if s.get("action_type") == "search"]
    eq(len(searches), 3, "search steps")
    eq(answer, "5", "forced answer")


def t_repeated_search_detection():
    """summarise_trajectory counts repeated queries (the stagnation signal)."""
    agent, gen, ret = make_agent([
        "Think.\nAction 1: Search[same query]",
        "Think.\nAction 2: Search[same query]",
        "Think.\nAction 3: Finish[3]",
    ])
    path, _ = agent.inference("q")
    stats = summarise_trajectory(path)

    eq(stats["n_searches"], 2, "searches")
    eq(stats["n_unique_searches"], 1, "unique searches")
    eq(stats["n_repeated_searches"], 1, "repeats")
    eq(stats["finished_by_action"], True, "finished by Finish action")


def t_observation_leakage_is_stripped():
    """
    If the model keeps generating past the stop sequence and writes its own
    Observation, clean_action must cut it off.
    """
    agent, gen, ret = make_agent([
        "Think.\nAction 1: Search[DPP chairs]\nObservation 1: I made this up.",
        "Done.\nAction 2: Finish[9]",
    ])
    path, answer = agent.inference("q")

    eq(answer, "9", "answer")
    eq(path[0]["search_query"], "DPP chairs", "hallucinated observation stripped")


def t_stop_sequences_passed_through():
    """ReAct's Observation stop variants reach the generator."""
    agent, gen, ret = make_agent(["Think.\nAction 1: Finish[1]"])
    agent.inference("q")

    stops = gen.calls[0]["stop"]
    assert "Observation 1:" in stops, f"stop sequences not passed: {stops}"


def t_minimal_stop_sequences():
    """
    Only suffix-dominated variants are dropped. The five Observation variants
    collapse to two; the "]" family is NOT reducible because "]\\n" is a
    substring but not a suffix of "]\\n\\n".
    """
    eq(minimal_stop_sequences([
        "\n\nObservation 1:", "\nObservation 1:", "Observation 1:",
        "Observation 1: ", "\nObservation 1: "]),
        ["Observation 1:", "Observation 1: "], "observation variants")

    eq(minimal_stop_sequences(["]\n", "]\n\n", " ]\n", " ]\n\n"]),
       ["]\n", "]\n\n"], "action-close variants")

    # Nothing is suffix-dominated here, so all six survive. This is why we do
    # not cap at 4 for vLLM: truncating would drop a real stop.
    eq(len(minimal_stop_sequences(
        ["]", "] ", "]\n", "]\n ", "]\n\n", "]\n\n "])), 6, "finish variants")

    eq(minimal_stop_sequences(["a", "a", None, ""]), ["a"], "dedupe and drop empties")


def t_trqa_compat_self_check():
    """
    The imported TRQA functions behave as the runner assumes: query/answer
    field precedence, scoring keys, and round-robin cross-step interleaving.
    """
    import trqa_compat
    problems = trqa_compat.self_check(verbose=False)
    assert not problems, "; ".join(problems)


def t_cross_step_interleave_matches_trqa():
    """
    TRQA interleaves by RANK across steps, not step by step. With two steps,
    the order is step1-rank1, step2-rank1, step1-rank2, ... and duplicates keep
    their first (highest) position.
    """
    from trqa_compat import _interleave_rank_lists_with_dedup, _get_passage_id

    step1 = [({"id": "a"}, 9.0), ({"id": "dup"}, 8.0), ({"id": "c"}, 7.0)]
    step2 = [({"id": "x"}, 9.5), ({"id": "dup"}, 8.5)]

    rows = _interleave_rank_lists_with_dedup([step1, step2], _get_passage_id)
    eq([r[0] for r in rows], ["a", "x", "dup", "c"], "interleaved order")

    # (pid, score, subquery_num, rank_in_subquery), both 1-based
    eq(rows[0][2:], (1, 1), "first row is subquery 1 rank 1")
    eq(rows[1][2:], (2, 1), "second row is subquery 2 rank 1")
    # "dup" is kept from step 1 rank 2, the first time it appears
    eq(rows[2][2:], (1, 2), "duplicate keeps its first position")


def t_shard_split_is_a_partition():
    """Shards cover every query exactly once and stay balanced."""
    from run_react_eval import contiguous_shard

    for total in (0, 1, 5, 7, 169):
        for num_shards in (1, 2, 3, 4):
            shards = [contiguous_shard(list(range(total)), num_shards, i)
                      for i in range(num_shards)]
            flat = [x for shard in shards for x in shard]
            eq(sorted(flat), list(range(total)), f"partition {total}/{num_shards}")
            if total:
                sizes = [len(s) for s in shards]
                assert max(sizes) - min(sizes) <= 1, \
                    f"unbalanced shards for {total}/{num_shards}: {sizes}"


def t_shard_boundaries_stable_across_resume():
    """
    Shard boundaries must not move as queries complete.

    Correct order: shard the full list, then drop completed queries.
    Broken order (what this used to do): drop completed queries, then shard a
    list that is shrinking, so every restart reassigns queries between shards.
    """
    from run_react_eval import contiguous_shard

    ids = [f"q{i}" for i in range(10)]
    shard0 = contiguous_shard(ids, 2, 0)
    shard1 = contiguous_shard(ids, 2, 1)

    # shard 0 got through three queries, then the job was killed
    done = set(shard0[:3])

    resumed0 = [q for q in contiguous_shard(ids, 2, 0) if q not in done]
    resumed1 = [q for q in contiguous_shard(ids, 2, 1) if q not in done]

    assert set(resumed0) <= set(shard0), "shard 0 must stay inside its block"
    eq(resumed1, shard1, "shard 1 is untouched by shard 0's progress")
    eq(set(resumed0) | done | set(resumed1), set(ids), "nothing lost")

    # Demonstrate the old ordering really did move the boundary: after three
    # queries complete, filtering first makes shard 0 reach into shard 1's
    # block, so those queries get processed twice.
    remaining = [q for q in ids if q not in done]
    broken0 = contiguous_shard(remaining, 2, 0)
    overlap = set(broken0) & set(shard1)
    assert overlap, \
        "filter-then-shard should pull shard 1's queries into shard 0"


def t_finalize_trec_dedupes_and_sorts(tmp="/tmp/_trec_test.txt"):
    """
    Interrupted runs can write a query's TREC block twice. finalize_trec keeps
    the newer block and restores (qid, rank) ordering.
    """
    from run_react_eval import finalize_trec

    with open(tmp, "w") as handle:
        handle.write("q2 Q0 docA 1 9.0000 r_sq1_rank1\n")
        handle.write("q1 Q0 stale 1 1.0000 r_sq1_rank1\n")   # first attempt
        handle.write("q1 Q0 stale 2 0.5000 r_sq1_rank2\n")
        handle.write("q1 Q0 fresh 1 2.0000 r_sq1_rank1\n")   # reprocessed
        handle.write("q1 Q0 fresh 2 1.0000 r_sq1_rank2\n")

    kept = finalize_trec(tmp)
    lines = [l.split() for l in open(tmp) if l.strip()]
    os.remove(tmp)

    eq(kept, 3, "lines kept")
    eq([(l[0], l[2]) for l in lines],
       [("q1", "fresh"), ("q1", "fresh"), ("q2", "docA")],
       "newer block kept, sorted by qid then rank")
    eq([l[3] for l in lines], ["1", "2", "1"], "ranks in order within qid")


def t_infrastructure_error_classification():
    """
    Transport/server failures are infrastructure. A model that never emits a
    parseable action is NOT: that is a real result and must be scored.
    """
    from run_react_eval import is_infrastructure_error

    class APIConnectionError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    assert is_infrastructure_error(APIConnectionError("refused"))
    assert is_infrastructure_error(RateLimitError("slow down"))
    assert is_infrastructure_error(TimeoutError("timed out"))
    assert is_infrastructure_error(ConnectionResetError("reset by peer"))
    assert is_infrastructure_error(RuntimeError("CUDA out of memory"))
    assert is_infrastructure_error(RuntimeError("503 Service Unavailable"))

    # The TRQA loop's own failure mode: the agent failed, not the server.
    assert not is_infrastructure_error(
        UnboundLocalError("local variable 'action_type' referenced before assignment"))
    assert not is_infrastructure_error(ValueError("bad answer format"))
    assert not is_infrastructure_error(KeyError("contents"))


def t_no_valid_action_ever():
    """
    KNOWN REPO BEHAVIOUR: if no iteration ever produces a parseable action,
    ReAct_Model.inference() reaches `if action_type != 'finish'` with
    action_type unbound and raises UnboundLocalError.

    Pinned here so we notice if it changes, and so the eval runner knows to
    catch it per query rather than lose the whole run.
    """
    agent, gen, ret = make_agent([
        "no action here", "still nothing",
        "no action here", "still nothing",
    ], max_iter=2)
    try:
        agent.inference("q")
    except UnboundLocalError:
        return
    raise AssertionError("expected UnboundLocalError from the repo's loop")


# ---------------------------------------------------------------------------

def main():
    print("ReAct mocked tests\n")
    for name, fn in [
        ("happy path: search then finish", t_happy_path),
        ("lookup branch", t_lookup_branch),
        ("lookup with no match", t_lookup_miss),
        ("invalid action text", t_invalid_action),
        ("retry when 'Action N:' missing", t_retry_branch_when_action_missing),
        ("forced finish keeps last character", t_forced_finish_keeps_last_character),
        ("forced finish without stop string truncates", t_forced_finish_without_stop_string_is_wrong),
        ("max_iter respected", t_max_iter_respected),
        ("repeated search detection", t_repeated_search_detection),
        ("hallucinated observation stripped", t_observation_leakage_is_stripped),
        ("stop sequences reach the generator", t_stop_sequences_passed_through),
        ("stop sequence reduction", t_minimal_stop_sequences),
        ("trqa_compat self-check", t_trqa_compat_self_check),
        ("cross-step interleave matches TRQA", t_cross_step_interleave_matches_trqa),
        ("shard split is a partition", t_shard_split_is_a_partition),
        ("shard boundaries stable across resume", t_shard_boundaries_stable_across_resume),
        ("TREC finalize dedupes and sorts", t_finalize_trec_dedupes_and_sorts),
        ("infrastructure vs agent error", t_infrastructure_error_classification),
        ("no valid action ever (repo UnboundLocalError)", t_no_valid_action_ever),
    ]:
        check(name, fn)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} passed")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())

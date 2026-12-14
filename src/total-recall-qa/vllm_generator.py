"""
vLLM-backed generator for the TRQA deep research agents.

WHY THIS FILE EXISTS
--------------------
The repo ships two generators in c5_task_evaluation/src/llm_generator.py:

  LLMGenerator_hf_local.generate(messages, stopping_criteria=None,
                                 max_new_tokens=1024, do_sample=True,
                                 temperature=0.7)
  LLMGenerator_api.generate(messages, temperature=0.0)

ReAct_Model.inference() calls the generator like this:

    self.generator.generate(
        messages,
        self.generate_stopping_criteria([...]),   # <-- POSITIONAL
        temperature=generation_temp)

With LLMGenerator_api that second positional argument lands in `temperature`,
which then collides with the `temperature=` keyword and raises

    TypeError: generate() got multiple values for argument 'temperature'

LLMGenerator_api also has no `.tokenizer`, which ReAct_Model's
generate_stopping_criteria() needs in order to build StopOnSequence.

So the repo's existing API generator cannot drive ReAct at all. This class
mirrors LLMGenerator_hf_local's signature exactly and translates the stop
sequences into vLLM's OpenAI-compatible `stop` parameter.

CONFIGURATION
-------------
Set the server address before running, either by editing VLLM_BASE_URL below
or by exporting the environment variables:

    export VLLM_BASE_URL="http://<node>:<port>/v1"
    export VLLM_MODEL="Qwen/Qwen2.5-7B-Instruct"
"""

import os
import warnings

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - only hit when openai is not installed
    OpenAI = None


# --- EDIT THESE (or set the matching environment variables) ------------------
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")  # vLLM ignores this by default
# -----------------------------------------------------------------------------

# OpenAI's own API caps `stop` at 4 sequences; vLLM's server does not, it
# forwards the whole list into SamplingParams. We therefore do NOT truncate by
# default, because dropping variants can let generation run past the intended
# stop (see minimal_stop_sequences for why the variants are not redundant).
# Set this to 4 if you ever point this generator at OpenAI or OpenRouter.
MAX_STOP_SEQUENCES = None


def minimal_stop_sequences(sequences):
    """
    Reduce a list of stop strings to the smallest equivalent set.

    ReAct passes redundant variants, e.g.

        ["\\n\\nObservation 1:", "\\nObservation 1:", "Observation 1:",
         "Observation 1: ", "\\nObservation 1: "]

    Stopping is checked as "does the text generated so far END WITH any stop
    string". So a sequence is genuinely redundant only when another kept
    sequence is a SUFFIX of it: "Observation 1:" is a suffix of
    "\\nObservation 1:", so the longer one can never fire first and can go.
    That takes this list from 5 to 2.

    Substring is NOT enough. "]\\n" is a substring of "]\\n\\n" but not a
    suffix, and tokenizers routinely emit "\\n\\n" as one token, so the text
    can jump from "...]" straight to "...]\\n\\n" without ever ending in
    "]\\n". Dropping it there would miss the stop.
    """
    seqs = [s for s in dict.fromkeys(sequences or []) if s]
    seqs.sort(key=len)  # shortest first: a dominating suffix is always shorter
    kept = []
    for s in seqs:
        if not any(s.endswith(k) for k in kept):
            kept.append(s)
    if MAX_STOP_SEQUENCES is not None and len(kept) > MAX_STOP_SEQUENCES:
        warnings.warn(
            f"{len(kept)} stop sequences after reduction; truncating to "
            f"{MAX_STOP_SEQUENCES}: {kept[:MAX_STOP_SEQUENCES]}")
        kept = kept[:MAX_STOP_SEQUENCES]
    return kept


def _coerce_stop(stopping_criteria):
    """
    Accept what ReAct_vLLM passes (a plain list of strings) and also tolerate a
    HuggingFace StoppingCriteriaList, so this generator still works if someone
    wires it to the unmodified ReAct_Model.
    """
    if stopping_criteria is None:
        return []
    if isinstance(stopping_criteria, str):
        return [stopping_criteria]
    out = []
    for item in stopping_criteria:
        if isinstance(item, str):
            out.append(item)
        else:
            # HuggingFace StopOnSequence keeps the decoded strings only as
            # token ids, so recover them via the tokenizer it was built with.
            ids = getattr(item, "target_ids", None)
            tok = getattr(item, "_tokenizer", None)
            if ids and tok is not None:
                out.extend(tok.decode(i) for i in ids)
    return out


class LLMGenerator_vllm:
    """
    Drop-in replacement for LLMGenerator_hf_local that talks to a vLLM server
    over its OpenAI-compatible endpoint.
    """

    def __init__(self, generation_model=None, base_url=None, api_key=None,
                 timeout=600, max_retries=3, include_stop_str_in_output=True):
        if OpenAI is None:
            raise ImportError("pip install openai")
        self.generator_model = generation_model or VLLM_MODEL
        self.base_url = base_url or VLLM_BASE_URL
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key or VLLM_API_KEY,
            timeout=timeout,
            max_retries=max_retries,
        )
        # ReAct's forced-finish branch does `pred_answer = output_text[:-1]`,
        # i.e. it assumes the closing "]" is still in the generated text. HF
        # StoppingCriteria leaves the stop string in; vLLM strips it by default.
        # Without this flag the last character of every forced answer is eaten
        # ("3]" -> "3" becomes "3" -> ""). Keep it True to match the HF path.
        self.include_stop_str_in_output = include_stop_str_in_output
        # Present so that attribute lookups on `.tokenizer` do not explode.
        self.tokenizer = None

    def generate(self, messages, stopping_criteria=None, max_new_tokens=1024,
                 do_sample=True, temperature=0.7):
        """
        Same signature and return shape as LLMGenerator_hf_local.generate:
        returns (output_text, output_tokens). output_tokens is None because the
        server does not hand back raw ids; no caller in ReAct uses it.
        """
        stop = minimal_stop_sequences(_coerce_stop(stopping_criteria))

        payload = {
            "model": self.generator_model,
            "messages": messages,
            "max_tokens": max_new_tokens,
            # do_sample=False in the repo means greedy; temperature 0 is the
            # OpenAI-API equivalent.
            "temperature": float(temperature) if do_sample else 0.0,
        }
        if stop:
            payload["stop"] = stop
            if self.include_stop_str_in_output:
                # vLLM-specific; harmless to omit if your server rejects it.
                payload["extra_body"] = {"include_stop_str_in_output": True}

        completion = self.client.chat.completions.create(**payload)
        output_text = completion.choices[0].message.content or ""
        return output_text, None


def check_server(base_url=None, model=None):
    """Quick connectivity probe. Returns (ok: bool, message: str)."""
    try:
        gen = LLMGenerator_vllm(generation_model=model, base_url=base_url)
        text, _ = gen.generate(
            [{"role": "user", "content": "Reply with the single word: ready"}],
            max_new_tokens=8, do_sample=False)
        return True, f"{gen.base_url} -> {text.strip()!r}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


if __name__ == "__main__":
    ok, msg = check_server()
    print(("OK   " if ok else "FAIL ") + msg)

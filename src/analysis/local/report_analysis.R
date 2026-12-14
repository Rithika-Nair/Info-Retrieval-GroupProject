# TRQA final report analysis
# Run from the repository root: Rscript src/analysis/local/report_analysis.R
# Table 1 requires the original TRQA test-set evaluation files.

library(tidyverse)
library(jsonlite)
library(knitr)
library(kableExtra)

# Table 1: Reproducibility
our_dir <- "results/phase1-reproducibility"
original_dir <- "results/original-trqa"
filename <- "evaluation_results_per_query_metrics.jsonl"
dir.create("tables", showWarnings = FALSE)

aggregate_metrics <- function(path) {
  con <- file(path, open = "r")
  on.exit(close(con))
  df <- stream_in(con, verbose = FALSE)
  get_mean <- function(x) {
    if (is.null(x) || all(is.na(x))) {
      return(NA_real_)
    }
    # Match the original TRQA aggregation:
    # missing per-query recall is treated as zero
    x[is.na(x)] <- 0
    mean(x) * 100
  }
  tibble(
    Metric = c("EM", "SM@20%", "ER@3", "ER@10", "ER@100", "ER@1000"),
    Value = c(
      get_mean(df[["exact_match"]]),
      get_mean(df$soft_matches[["20.0"]]),
      get_mean(df[["entity_recall@3"]]),
      get_mean(df[["entity_recall@10"]]),
      get_mean(df[["entity_recall@100"]]),
      get_mean(df[["entity_recall@1000"]])
    )
  )
}

phase1_long <- map_dfr(c("wiki1", "ecommerce"), function(dataset) {
  paths <- c(
    Retrieval_Original = file.path(original_dir, paste0(dataset, "_test"), "retrieval_rerank_l6", filename),
    Retrieval_Ours = file.path(our_dir, "single-turn", dataset, filename),
    ReAct_Original = file.path(original_dir, paste0(dataset, "_test"), "generation_deep_research_react", filename),
    ReAct_Ours = file.path(our_dir, "react-baseline", dataset, filename)
  )
  imap_dfr(paths, function(path, run) {
    aggregate_metrics(path) %>% mutate(Dataset = dataset, Run = run)
  })
})

phase1_results <- phase1_long %>%
  separate(Run, into = c("Method", "Source"), sep = "_") %>%
  filter(
    !(Method == "Retrieval" & Metric %in% c("EM", "SM@20%")),
    !(Method == "ReAct" & Metric == "ER@10")
  ) %>%
  mutate(
    Method = factor(Method, levels = c("Retrieval", "ReAct")),
    Metric = factor(Metric, levels = c("EM", "SM@20%", "ER@3", "ER@10", "ER@100", "ER@1000"))
  ) %>%
  pivot_wider(names_from = c(Dataset, Source), values_from = Value) %>%
  arrange(Method, Metric) %>%
  select(Method, Metric, wiki1_Original, wiki1_Ours, ecommerce_Original, ecommerce_Ours)

if (interactive()) View(phase1_results)
options(knitr.kable.NA = "--")
phase1_table <- phase1_results %>%
  select(-Method) %>%
  kable(format = "latex", booktabs = TRUE, digits = 2,
        align = c("l", "r", "r", "r", "r"),
        col.names = c("Metric", "Orig.", "Ours", "Orig.", "Ours"),
        caption = paste("Comparison of original TRQA test-set results",
                        "and reproduced validation-set results (\\%)."),
        label = "phase1_results", escape = TRUE) %>%
  add_header_above(c(" " = 1, "Wiki1" = 2, "Ecommerce" = 2)) %>%
  pack_rows("Single-turn retrieval", 1, 4) %>%
  pack_rows("End-to-end ReAct", 5, 9) %>%
  kable_styling(latex_options = "hold_position", font_size = 8)
cat(phase1_table)

phase1_preview <- phase1_results %>%
  select(-Method) %>%
  kable(format = "html", digits = 2, align = c("l", "r", "r", "r", "r"),
        col.names = c("Metric", "Orig.", "Ours", "Orig.", "Ours"),
        caption = "Comparison of original and reproduced TRQA results (%)") %>%
  add_header_above(c(" " = 1, "Wiki1" = 2, "Ecommerce" = 2)) %>%
  pack_rows("Single-turn retrieval", 1, 4) %>%
  pack_rows("End-to-end ReAct", 5, 9) %>%
  kable_styling(full_width = FALSE, bootstrap_options = "condensed", font_size = 12)
phase1_preview
writeLines(as.character(phase1_table), "tables/phase1_results.tex")

# Table 2: Early-fusion performance
analysis_dir <- "results/phase2-query-decomposition/analysis"
phase2_long <- map_dfr(c("wiki1", "ecommerce"), function(dataset) {
  read_csv(file.path(analysis_dir, dataset, "significance_final.csv"),
           show_col_types = FALSE) %>% mutate(Dataset = dataset)
})
metric_labels <- c(
  "exact match" = "EM", "soft match 20%" = "SM@20%",
  "entity recall@3" = "ER@3", "entity recall@100" = "ER@100",
  "entity recall@1000" = "ER@1000"
)
phase2_results <- phase2_long %>%
  filter(metric %in% names(metric_labels)) %>%
  mutate(
    Metric = recode(metric, !!!metric_labels),
    Metric = factor(Metric, levels = unname(metric_labels)),
    Baseline = sprintf("%.2f", baseline * 100),
    Early = paste0(sprintf("%.2f", system * 100), if_else(p_raw < 0.05, "*", ""))
  ) %>%
  select(Metric, Dataset, Baseline, Early) %>%
  pivot_wider(names_from = Dataset, values_from = c(Baseline, Early)) %>%
  arrange(Metric) %>%
  select(Metric, Baseline_wiki1, Early_wiki1, Baseline_ecommerce, Early_ecommerce)
if (interactive()) View(phase2_results)
phase2_preview <- phase2_results %>%
  kable(format = "html", align = c("l", "r", "r", "r", "r"),
        col.names = c("Metric", "Base.", "Early", "Base.", "Early"),
        caption = "Baseline and early-fusion performance (%)") %>%
  add_header_above(c(" " = 1, "Wiki1" = 2, "Ecommerce" = 2)) %>%
  kable_styling(full_width = FALSE, bootstrap_options = "condensed", font_size = 12) %>%
  footnote(general = paste("* indicates unadjusted p < 0.05.",
                           "No differences remain significant after Holm correction."), general_title = "")
phase2_preview
phase2_table <- phase2_results %>%
  kable(format = "latex", booktabs = TRUE, align = c("l", "r", "r", "r", "r"),
        col.names = c("Metric", "Base.", "Early", "Base.", "Early"),
        caption = "Baseline and early-fusion performance (%).",
        label = "phase2_results", escape = TRUE) %>%
  add_header_above(c(" " = 1, "Wiki1" = 2, "Ecommerce" = 2)) %>%
  kable_styling(latex_options = "hold_position", font_size = 8) %>%
  footnote(general = paste("* indicates unadjusted p < 0.05.",
                           "No differences remain significant after Holm correction."),
           general_title = "", threeparttable = TRUE)
writeLines(as.character(phase2_table), "tables/phase2_results.tex")

# Figure analysis (plotting code recovered after the original script was lost)
intensity <- read_csv("src/analysis/local/TRQA_decomposition_intensity_per_query.csv", show_col_types = FALSE)
dir.create("figures", showWarnings = FALSE)

# Figure 1: Retrieval-answer performance disconnect
outcome_levels <- c("Worse", "Same", "Better")
disconnect <- intensity %>%
  mutate(Retrieval = factor(str_to_title(outcome_recall1000), levels = outcome_levels),
         Answer = factor(str_to_title(outcome_sm20), levels = outcome_levels)) %>%
  count(Retrieval, Answer, .drop = FALSE) %>%
  group_by(Retrieval) %>%
  mutate(Percentage = 100 * n / sum(n), Label = sprintf("%d\n(%.1f%%)", n, Percentage)) %>%
  ungroup()
print(disconnect)
p_disconnect <- ggplot(disconnect, aes(x = Retrieval, y = Answer, fill = Percentage)) +
  geom_tile(colour = "white", linewidth = 0.8) +
  geom_text(aes(label = Label, colour = Percentage > 50), size = 3.5) +
  scale_colour_manual(values = c("FALSE" = "black", "TRUE" = "white"), guide = "none") +
  scale_fill_gradient(low = "#F2F5F8", high = "#24557A", limits = c(0, 100), name = "%") +
  labs(x = "Change in ER@1000", y = "Change in SM@20%") +
  theme_minimal(base_size = 11) +
  theme(panel.grid = element_blank(), axis.title = element_text(face = "bold"))
print(p_disconnect)
ggsave("figures/retrieval_answer_disconnect.png", p_disconnect,
       width = 5, height = 3.5, dpi = 300)

# Figure 2: Decomposition intensity
intensity_summary <- intensity %>%
  filter(max_subqueries >= 1) %>%
  mutate(Dataset = factor(dataset, levels = c("wiki1", "ecommerce"), labels = c("Wiki1", "Ecommerce")),
         Group = case_when(max_subqueries == 1 ~ "1", max_subqueries == 2 ~ "2",
                           max_subqueries == 3 ~ "3", max_subqueries >= 4 ~ "4–5"),
         Group = factor(Group, levels = c("1", "2", "3", "4–5"))) %>%
  group_by(Dataset, Group) %>%
  summarise(n = n(), `ER@1000` = mean(delta_recall1000) * 100,
            EM = mean(delta_em) * 100, .groups = "drop")
print(intensity_summary)
intensity_plot_data <- intensity_summary %>%
  mutate(GroupLabel = paste0(Group, "\n(n=", n, ")")) %>%
  arrange(Dataset, Group) %>%
  mutate(GroupLabel = factor(GroupLabel, levels = unique(GroupLabel))) %>%
  pivot_longer(cols = c(`ER@1000`, EM), names_to = "Metric", values_to = "Change") %>%
  mutate(Metric = factor(Metric, levels = c("ER@1000", "EM")))
p_intensity <- ggplot(intensity_plot_data, aes(x = GroupLabel, y = Change, fill = Metric)) +
  geom_hline(yintercept = 0, colour = "grey40", linewidth = 0.4) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~ Dataset, scales = "free_x", nrow = 1) +
  scale_fill_manual(values = c("ER@1000" = "#3976A8", "EM" = "#D68C45")) +
  labs(x = "Maximum subqueries per search", y = "Change (percentage points)", fill = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom", panel.grid.major.x = element_blank(),
        panel.grid.minor = element_blank(), strip.text = element_text(face = "bold"),
        axis.title = element_text(face = "bold"))
print(p_intensity)
ggsave("figures/decomposition_intensity.png", p_intensity,
       width = 7, height = 3.5, dpi = 300)

# Supplementary descriptive statistics
intensity %>% group_by(dataset) %>%
  summarise(Questions = n(), Recall_changed = sum(delta_recall1000 != 0),
            Recall_changed_pct = 100 * mean(delta_recall1000 != 0), .groups = "drop") %>% print()
intensity %>% filter(delta_recall1000 > 0) %>% count(outcome_sm20) %>%
  mutate(Percentage = 100 * n / sum(n)) %>% print()
intensity %>% group_by(dataset) %>%
  summarise(Spearman_rho = cor(mean_subqueries, delta_em, method = "spearman", use = "complete.obs"),
            .groups = "drop") %>% print()

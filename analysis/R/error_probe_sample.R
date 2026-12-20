# Error probe (question A, step 1a): a sample of incidents for checking the RA codes.
#
# Source: #6's 5-fold cross-validation, baseline ConfliBERT. Every incident was
# scored once by a model that never trained on it, on target type (16 labels)
# and action type, with the same folds.
#
# Disagreements: the model is very confident and the RA code says the opposite
# (RA yes, model < 0.05; or RA no, model > 0.95). The pool is large (about 1,900
# label decisions on target type, 440 on action type), so the sample is spread
# across label x direction cells, at random within each cell; the key sheet keeps
# each cell's pool size so rates can be weighted back to the pool.
# Left out: aspiring politician and high-caste landowner (about 25 cases each;
# the model never learns them, so its "no" says nothing about the RA code).
#
# Agreements: incidents where the model's labels (probability > 0.5) match the
# RA codes on both tasks; a control for errors the RAs and the model share.
#
# Rows are shuffled; which group a row belongs to is in the key sheet only.
#
# Run from the repository root: Rscript analysis/R/error_probe_sample.R

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(openxlsx)
})

set.seed(2026)
n_disagree <- c("target-type-16" = 70, "action-type" = 30)
n_agree <- 30
strong <- 0.05
skip <- c("aspiring_politician", "high_caste_landowner")
out_dir <- "analysis/error-probe"

read_scores <- function(task) {
  read_csv(sprintf("analysis/results/rare-categories/scores-%s.csv.gz", task),
           show_col_types = FALSE) |>
    filter(model == "conflibert", strategy == "baseline") |>
    select(row, incident_number, starts_with("true_"), starts_with("prob_"))
}
scores <- list("target-type-16" = read_scores("target-type-16"),
               "action-type" = read_scores("action-type"))

long <- function(s, task) {
  s |>
    pivot_longer(c(starts_with("true_"), starts_with("prob_")),
                 names_to = c(".value", "label"), names_pattern = "(true|prob)_(.*)") |>
    mutate(task = task)
}
decisions <- bind_rows(lapply(names(scores), \(t) long(scores[[t]], t)))

# summaries: `row` is the 0-based row of the task's data file
texts <- read_csv("data/target_type.csv", show_col_types = FALSE) |>
  mutate(row = row_number() - 1) |>
  select(row, incident_number_data = incident_number, incident_summary)
stopifnot(all(scores[["target-type-16"]]$incident_number ==
                texts$incident_number_data[scores[["target-type-16"]]$row + 1], na.rm = TRUE))

# --- disagreements: spread each task's sample over its label x direction cells
pool <- decisions |>
  filter(!label %in% skip,
         (true == 1 & prob < strong) | (true == 0 & prob > 1 - strong)) |>
  mutate(direction = if_else(true == 1, "RA yes, model no", "RA no, model yes"))

allocate <- function(sizes, n) {          # equal shares, capped at each cell's size
  take <- setNames(rep(0, length(sizes)), names(sizes))
  while (n > 0 && any(take < sizes)) {
    open <- names(sizes)[take < sizes]
    for (cell in sample(open)) { if (n == 0) break; take[cell] <- take[cell] + 1; n <- n - 1 }
  }
  take
}

drawn <- list(); used <- integer(0)
for (task in names(n_disagree)) {
  p <- pool |> filter(task == !!task) |> mutate(cell = paste(label, direction, sep = " | "))
  sizes <- table(p$cell); sizes <- setNames(as.numeric(sizes), names(sizes))
  take <- allocate(sizes, n_disagree[[task]])
  for (cell in names(take)[take > 0]) {
    cand <- p |> filter(cell == !!cell, !row %in% used)
    pick <- cand[sample(nrow(cand), min(take[[cell]], nrow(cand))), ]
    used <- c(used, pick$row)
    drawn[[length(drawn) + 1]] <- pick |> mutate(group = "disagreement", pool_size = sizes[[.env$cell]])
  }
}
disagree <- bind_rows(drawn)

# --- agreements: model labels match RA codes on both tasks
labels_of <- function(s, kind, cut = 0.5) {
  cols <- grep(paste0("^", kind, "_"), names(s), value = TRUE)
  m <- as.matrix(s[cols]); if (kind == "prob") m <- m > cut
  apply(m, 1, \(r) paste(sub(paste0("^", kind, "_"), "", cols[r == 1 | r == TRUE]), collapse = ", "))
}
codes <- lapply(scores, \(s) tibble(row = s$row,
                                    ra = labels_of(s, "true"), model = labels_of(s, "prob")))
both <- inner_join(codes[["target-type-16"]], codes[["action-type"]], by = "row",
                   suffix = c("_target", "_action"))
agree <- both |>
  filter(ra_target == model_target, ra_action == model_action, !row %in% used) |>
  slice_sample(n = n_agree) |>
  mutate(group = "agreement", task = NA, label = NA, direction = NA, true = NA, prob = NA,
         pool_size = sum(both$ra_target == both$model_target & both$ra_action == both$model_action))

# --- assemble: one row per incident, shuffled
nice <- \(x) gsub("_", " ", x)
sample_rows <- bind_rows(disagree |> select(row, group, task, label, direction, true, prob, pool_size),
                         agree |> select(row, group, task, label, direction, true, prob, pool_size)) |>
  slice_sample(prop = 1) |>
  mutate(id = row_number()) |>
  left_join(both, by = "row") |>
  left_join(texts, by = "row")

review <- sample_rows |>
  transmute(
    id, incident_number = incident_number_data, summary = incident_summary,
    question = if_else(group == "disagreement",
      sprintf("%s: %s? RA says %s, model says %s (%.2f)",
              if_else(task == "action-type", "Action", "Target"), nice(label),
              if_else(true == 1, "YES", "NO"), if_else(true == 1, "NO", "YES"), prob),
      "Check all codes"),
    `RA target` = nice(ra_target), `model target` = nice(model_target),
    `RA action` = nice(ra_action), `model action` = nice(model_action),
    verdict = "", `correct codes, if different` = "", note = "")

key <- sample_rows |>
  transmute(id, incident_number = incident_number_data, row, group, task, label, direction,
            ra_code = true, model_prob = round(prob, 4), pool_size)

instructions <- data.frame(Instructions = c(
  "Each row is one incident. Read the summary, then judge the codes.",
  "Disagreement rows name one label in 'question': the model is very confident the RA code is wrong on that label.",
  "Rows that say 'Check all codes' are controls where the model and the RA agree; check whether both are right.",
  "verdict: RA right / RA wrong / ambiguous (for controls: both right / both wrong / ambiguous).",
  "correct codes, if different: the codes you would give, in your own words.",
  "note: anything systematic (a convention, a confusing category, a summary that can't be coded).",
  "Codes are those with model probability above 0.5; the RA codes are the original hand codes.",
  "The key sheet says which group each row is in; leave it until you're done if you want to judge without knowing."
))

dir.create(out_dir, showWarnings = FALSE)
wb <- createWorkbook()
addWorksheet(wb, "instructions"); writeData(wb, "instructions", instructions)
setColWidths(wb, "instructions", 1, 120)
addWorksheet(wb, "review"); writeData(wb, "review", review)
setColWidths(wb, "review", 1:11, c(5, 10, 80, 40, 25, 25, 20, 20, 14, 30, 30))
addStyle(wb, "review", createStyle(wrapText = TRUE, valign = "top"),
         rows = 1:(nrow(review) + 1), cols = 1:11, gridExpand = TRUE)
freezePane(wb, "review", firstRow = TRUE)
dataValidation(wb, "review", cols = 9, rows = 2:(nrow(review) + 1), type = "list",
               value = '"RA right,RA wrong,both right,both wrong,ambiguous"')
addWorksheet(wb, "key"); writeData(wb, "key", key)
saveWorkbook(wb, file.path(out_dir, "error_probe_sample.xlsx"), overwrite = TRUE)

cat(sprintf("%d rows (%d disagreements, %d agreements) -> %s\n", nrow(review),
            nrow(disagree), nrow(agree), file.path(out_dir, "error_probe_sample.xlsx")))
print(count(key, group, task, direction))

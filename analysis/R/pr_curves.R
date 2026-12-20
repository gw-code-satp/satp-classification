# Precision-recall curves for the rare-category strategies (#6), each against the baseline.
#
# Each panel is one strategy and one label: the strategy's curve (every possible cutoff) in blue over the baseline's
# in grey, with points where the three decision rules land. A strategy that only moves the cutoff shows as points
# sliding along a shared curve; one that ranks incidents better shows as a blue curve above the grey one.
#
# Reads analysis/results/rare-categories/ (written by models/classification-models/experiments/collect_cv.py):
#   scores-<task>.csv.gz   held-out scores of every run (five rounds pooled per strategy)
#   per_label.csv          precision and recall under each decision rule
#
# Curves pool the five rounds' held-out scores; each round has its own model and picks its own cutoffs, so a
# decision-rule point can sit slightly off its pooled curve.

library(dplyr)
library(readr)
library(purrr)
library(ggplot2)

pr_strategies <- c(baseline = "Baseline", focal = "Focal loss", `class-weights` = "Class weights",
                   `weighted-sampling` = "Weighted sampling", backtranslation = "Back-translation",
                   paraphrase = "Paraphrase", `backtranslation-focal` = "Back-translation + focal",
                   `backtranslation-filtered` = "Back-translation, filtered")
pr_rules <- c(`cutoff-0.5` = "Cutoff 0.5", `per-label` = "Per-label cutoff",
              `temp-shared` = "Temperature + shared cutoff")
pr_label_names <- c(mining_company = "Mining company", non_maoist_armed_group = "Non-Maoist armed group",
                    businessman = "Businessman", former_maoist = "Former Maoist",
                    high_caste_landowner = "High-caste landowner", aspiring_politician = "Aspiring politician",
                    government_officials = "Government officials", other_elite = "Other elite",
                    police_informer = "Police informer", private_property = "Private property",
                    government_infrastructure = "Government infrastructure")

# Precision and recall at every cutoff, from the highest score down. Points before the first true case
# (precision 0 at recall 0) are dropped, so a curve starts at its first hit rather than at the origin.
pr_curve <- function(p, y) {
  o <- order(p, decreasing = TRUE)
  y <- y[o]
  tp <- cumsum(y)
  keep <- tp > 0
  tibble(recall = tp[keep] / sum(y), precision = tp[keep] / seq_along(y)[keep])
}

read_rare_results <- function(dir = "results/rare-categories", task = "target-type-16") {
  list(scores = read_csv(file.path(dir, paste0("scores-", task, ".csv.gz")), show_col_types = FALSE),
       per_label = read_csv(file.path(dir, "per_label.csv"), show_col_types = FALSE) |>
         filter(task == !!task, scored_on == "all"))
}

pr_curve_grid <- function(results, labels, strategies = c("focal", "class-weights", "weighted-sampling",
                                                          "backtranslation", "paraphrase"),
                          model = "conflibert", blue = "#257de0", grey = "#9a9a9a") {
  scores <- filter(results$scores, model == !!model)
  strategies <- intersect(strategies, unique(scores$strategy))          # a strategy still running is skipped
  curves <- map_dfr(c("baseline", strategies), function(s) {
    d <- filter(scores, strategy == s)
    map_dfr(labels, \(l) pr_curve(d[[paste0("prob_", l)]], d[[paste0("true_", l)]]) |>
              mutate(strategy = s, label = l))
  })
  points <- results$per_label |>
    filter(model == !!model, label %in% labels, strategy %in% c("baseline", strategies)) |>
    select(strategy, decision, label, precision, recall)

  # every strategy panel carries the baseline as grey context
  with_baseline <- function(df) map_dfr(strategies, \(s) bind_rows(
    filter(df, strategy == "baseline") |> mutate(who = "Baseline"),
    filter(df, strategy == s) |> mutate(who = "Strategy")) |> mutate(panel = s))
  tidy <- function(df) mutate(df, panel = factor(pr_strategies[panel], pr_strategies[strategies]),
                              label = factor(pr_label_names[label], pr_label_names[labels]))
  curves <- tidy(with_baseline(curves))
  points <- tidy(with_baseline(points)) |> mutate(decision = factor(pr_rules[decision], pr_rules))

  ggplot(mapping = aes(recall, precision, colour = who)) +
    geom_step(data = curves, linewidth = 0.5, direction = "vh") +
    geom_point(data = points, aes(shape = decision), size = 2.4, stroke = 0.9, fill = "white") +
    facet_grid(label ~ panel) +
    scale_colour_manual(values = c(Baseline = grey, Strategy = blue), name = NULL) +
    scale_shape_manual(values = c(16, 21, 17), name = NULL, drop = FALSE) +
    scale_x_continuous("Recall (share of true cases found)", limits = c(0, 1), breaks = c(0, .5, 1)) +
    scale_y_continuous("Precision (share of flagged cases that are true)", limits = c(0, 1),
                       breaks = c(0, .5, 1)) +
    coord_equal() +
    theme_minimal(base_size = 10) +
    theme(panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "grey92"),
          legend.position = "top", strip.text = element_text(face = "bold"),
          panel.spacing = unit(0.8, "lines"))
}

# Repeated-measures analyses of the published animal measurements.
args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grepl("^--file=", args)])))
source(file.path(script_dir, "paths.R"))
library(afex)
library(emmeans)

for (panel in c("d", "e", "f", "i")) {
  measurements <- read.csv(input_path(paste0("animal/fig5_", panel, "_long.csv")))
  # The reported bright-light omnibus tests use the illuminated interval (minutes 5-8).
  if (panel == "f") measurements <- measurements[measurements$time %in% 5:8, ]
  measurements$subject <- factor(measurements$subject)
  measurements$group <- factor(measurements$group)
  measurements$time <- factor(measurements$time)
  correction <- if (panel == "d") "none" else "GG"
  fit <- aov_ez("subject", "value", measurements, between = "group", within = "time",
                type = 3, anova_table = list(correction = correction, es = "ges"))
  write.csv(as.data.frame(fit$anova_table), result_path(paste0("animal/fig5_", panel, "_anova.csv")))
  adjustment <- if (panel == "f") "tukey" else "none"
  overall <- pairs(emmeans(fit, ~ group), adjust = adjustment)
  by_time <- pairs(emmeans(fit, ~ group | time), adjust = adjustment)
  write.csv(as.data.frame(overall), result_path(paste0("animal/fig5_", panel, "_group_contrasts.csv")), row.names = FALSE)
  write.csv(as.data.frame(by_time), result_path(paste0("animal/fig5_", panel, "_time_contrasts.csv")), row.names = FALSE)
}
writeLines(capture.output(sessionInfo()), result_path("animal/sessionInfo.txt"))

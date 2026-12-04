# Portable paths shared by the paper's R analyses.
paper_root <- normalizePath(file.path(script_dir, ".."), mustWork = TRUE)
data_root <- normalizePath(Sys.getenv("ZOOM_DATA_ROOT", file.path(paper_root, "data", "AHBA_sc")), mustWork = TRUE)
output_root <- Sys.getenv("ZOOM_OUTPUT_ROOT", file.path(paper_root, "results"))
dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
output_root <- normalizePath(output_root, mustWork = TRUE)
n_jobs <- as.integer(Sys.getenv("ZOOM_N_JOBS", Sys.getenv("SLURM_CPUS_PER_TASK", "1")))
stopifnot(!is.na(n_jobs), n_jobs >= 1)

input_path <- function(relative) {
  if (grepl("^/|(^|/)\\.\\.(/|$)", relative)) stop("Use a relative data path.")
  candidates <- c(file.path(output_root, "derived", relative), file.path(data_root, relative))
  found <- candidates[file.exists(candidates)]
  if (length(found) == 0) stop(paste("Missing input:", relative))
  found[[1]]
}

result_path <- function(relative) {
  if (grepl("^/|(^|/)\\.\\.(/|$)", relative)) stop("Use a relative output path.")
  path <- file.path(output_root, "derived", relative)
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  path
}

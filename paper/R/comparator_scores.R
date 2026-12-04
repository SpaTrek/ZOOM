# UCell and VAM scores for receptor and simulated-phenotype benchmarks.
args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grepl("^--file=", args)])))
source(file.path(script_dir, "paths.R"))
source(file.path(script_dir, "comparator_helpers.R"))
library(Seurat)
library(VAM)
library(UCell)
library(progress)

mode <- commandArgs(trailingOnly = TRUE)
if (length(mode) != 1 || !mode %in% c("receptors", "simulations")) {
  stop("Supply one analysis: receptors or simulations.")
}
object <- readRDS(input_path("dataset_reannot/adult_ctx_reannot_metacell.rds"))
for (layer in c("data", "counts")) {
  rownames(object@assays$RNA@layers[[layer]]) <- rownames(object)
  colnames(object@assays$RNA@layers[[layer]]) <- colnames(object)
}
if (mode == "receptors") {
  phenotypes <- c("MU", "KAPPA", "HTR1A", "HTR4", "GABRA5", "CNR1")
  sizes <- c(30, 50, 75, 100, 150, 200, 250, 300, 400, 500)
  folder <- "HCPMMP"
} else {
  phenotypes <- c("L23IT", "L6CT", "SST", "Astro", "Micro", "L23IT_Astro", "Oligo_VLMC")
  sizes <- 30
  folder <- "HCPMMP/CellTypeMixed"
}
for (size in sizes) {
  signatures <- setNames(vector("list", length(phenotypes)), phenotypes)
  for (phenotype in phenotypes) {
    current <- paste0(folder, "/", phenotype, "/PLS_report.csv")
    archived <- paste0(folder, "/", phenotype, "/PLS_report_", phenotype, ".csv")
    report_path <- tryCatch(input_path(current), error = function(e) input_path(archived))
    report <- read.csv(report_path, row.names = 1)
    report <- report[order(report$p_perm, -report$Weight), ]
    report <- report[report$Sign > 0, ]
    n_genes <- if (mode == "simulations" && grepl("_", phenotype)) 50 else size
    signatures[[phenotype]] <- head(rownames(report), n_genes)
    stopifnot(all(signatures[[phenotype]] %in% rownames(object)))
  }
  object <- AddModuleScore_UCell(object, features = signatures, name = NULL, ncores = n_jobs)
  ucell <- object@meta.data[, phenotypes, drop = FALSE]
  vam <- as.data.frame(VAM_Seurat(object, signatures)$distance.sq)
  for (method in c("UCell", "VAM")) {
    result <- if (method == "UCell") ucell else vam
    relative <- if (mode == "receptors") {
      paste0("Revision/Receptor_Benchmark/", method, "_", size, "genes.csv")
    } else {
      paste0("Revision/SBP_simulation/CellTypeMixed_", method, ".csv")
    }
    write.csv(result, result_path(relative))
  }
}
writeLines(capture.output(sessionInfo()), result_path(paste0("derived_benchmarks/", mode, "_R_sessionInfo.txt")))

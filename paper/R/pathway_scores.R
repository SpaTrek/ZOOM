# GSS-based UCell scores for the seven displayed pathways.
args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grepl("^--file=", args)])))
source(file.path(script_dir, "paths.R"))
library(Seurat)
library(UCell)
library(Matrix)

gss <- t(readMM(input_path("derived_reference/gss.mtx")))
genes <- rownames(read.csv(input_path("derived_reference/gss_genes.csv"), row.names = 1))
cells <- rownames(read.csv(input_path("derived_reference/gss_cells.csv"), row.names = 1))
stopifnot(nrow(gss) == length(genes), ncol(gss) == length(cells),
          !anyDuplicated(genes), !anyDuplicated(cells))
dimnames(gss) <- list(genes, cells)
object <- CreateSeuratObject(counts = gss, min.cells = 0, min.features = 0)
lines <- strsplit(readLines(input_path("DEG/GMT/GO_Biological_Process_2025.gmt")), "\t")
sets <- setNames(lapply(lines, function(x) x[-c(1, 2)]), sapply(lines, `[[`, 1))
terms <- names(read.csv(input_path("source_data/Pathways/UCell_scores.csv"),
                       nrows = 0, row.names = 1, check.names = FALSE))
stopifnot(length(terms) == 7, all(terms %in% names(sets)))
sets <- lapply(sets[terms], intersect, y = genes)
object <- AddModuleScore_UCell(object, features = sets, slot = "counts", name = NULL, ncores = n_jobs)
write.csv(object@meta.data[cells, terms, drop = FALSE], result_path("source_data/Pathways/UCell_scores.csv"))
writeLines(capture.output(sessionInfo()), result_path("derived_reference/UCell_sessionInfo.txt"))

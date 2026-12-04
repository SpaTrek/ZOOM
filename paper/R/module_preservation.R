# Project a consensus network into the held-out datasets and assess preservation.
args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grepl("^--file=", args)])))
source(file.path(script_dir, "paths.R"))
library(Seurat)
library(WGCNA)
library(hdWGCNA)
set.seed(114514)
enableWGCNAThreads(nThreads = n_jobs)

arguments <- commandArgs(trailingOnly = TRUE)
group <- if (length(arguments)) arguments[[1]] else "L5/6 IT Car3"
stem <- gsub("/", "", group, fixed = TRUE)
object <- readRDS(input_path("dataset_reannot/adult_ctx_reannot_scale_metacell.rds"))
object@misc <- readRDS(input_path(paste0("dataset_reannot/hdWGCNA_results/", stem, "_hdWGCNA.rds")))
object@misc$active_wgcna <- group
training_datasets <- names(object@misc[[group]]$multiExpr)
training <- colnames(object)[object$Dataset %in% training_datasets]
reference <- subset(object, cells = training)
query <- subset(object, cells = setdiff(colnames(object), training))
query@misc <- list()
query <- ProjectModules(query, seurat_ref = reference, group.by.vars = "Dataset",
                        wgcna_name = group, wgcna_name_proj = group, assay = "RNA")
reference <- SetDatExpr(reference, group_name = group, group.by = "Class")
query <- SetDatExpr(query, group_name = group, group.by = "Class")
# Preserve the original permutation implementation and seed.
query <- ModulePreservation(query, seurat_ref = reference, parallel = FALSE,
                            name = group, verbose = 3, n_permutations = 200, seed = 114514)
saveRDS(query, result_path(paste0("dataset_reannot/ModulePreservation/", stem, "_query.rds")))
writeLines(capture.output(sessionInfo()), result_path("derived_network/preservation_sessionInfo.txt"))

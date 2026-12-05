# Export the archived topological overlap matrix for network figure rendering.
args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grepl("^--file=", args)])))
source(file.path(script_dir, "paths.R"))
library(hdWGCNA)
library(Seurat)

group <- "L5/6 IT Car3"
object <- readRDS(input_path("dataset_reannot/adult_ctx_reannot_metacell.rds"))
object@misc <- readRDS(input_path("dataset_reannot/hdWGCNA_results/L56 IT Car3_hdWGCNA.rds"))
object@misc$active_wgcna <- group
object@misc[[group]]$wgcna_net$TOMFiles <- input_path("dataset_reannot/TOM/L56 IT Car3_TOM.rda")
tom <- GetTOM(object, wgcna_name = group)
nodes <- read.csv(input_path("source_data/hdWGCNA/modules.csv"), row.names = 1, check.names = FALSE)
stopifnot(all(rownames(nodes) %in% rownames(tom)))
tom <- tom[rownames(nodes), rownames(nodes), drop = FALSE]
indices <- which(lower.tri(tom) & is.finite(tom) & tom > 0, arr.ind = TRUE)
edges <- data.frame(gene1 = rownames(tom)[indices[, 1]], gene2 = colnames(tom)[indices[, 2]],
                    weight = tom[indices])
write.csv(edges, result_path("derived_network/Car3_edges.csv"))
set.seed(12345)
object <- ResetModuleColors(object, list("L5/6 IT Car3-M6" = "#023481"))
network_dir <- dirname(result_path("derived_network/m6/placeholder"))
module <- paste0(group, "-M6")
network_file <- file.path(network_dir, paste0(module, ".pdf"))
# hdWGCNA retains slashes in module names when constructing output paths.
dir.create(dirname(network_file), recursive = TRUE, showWarnings = FALSE)
ModuleNetworkPlot(object, outdir = network_dir, mods = module,
                  n_inner = 20, n_outer = 30, n_conns = Inf,
                  plot_size = c(10, 10), vertex.label.cex = 1)
stopifnot(file.exists(network_file))
file.copy(network_file, result_path("derived_network/M6_network.pdf"), overwrite = TRUE)
writeLines(capture.output(sessionInfo()), result_path("derived_network/sessionInfo.txt"))

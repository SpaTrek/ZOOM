# Consensus co-expression analysis of the Car3 population.
args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grepl("^--file=", args)])))
source(file.path(script_dir, "paths.R"))
library(Seurat)
library(WGCNA)
library(hdWGCNA)
library(dplyr)
set.seed(114514)
enableWGCNAThreads(nThreads = n_jobs)

SetMultiExpr_custom <- function(
    seurat_obj, group_name, use_metacells=TRUE, group.by=NULL,
    multi.group.by = NULL, multi_groups = NULL, assay=NULL,
    slot='data', layer = 'data', mat=NULL, mat_group_delim=3,
    wgcna_name=NULL, ...){

  # get data from active assay if wgcna_name is not given
  if(is.null(wgcna_name)){wgcna_name <- seurat_obj@misc$active_wgcna}
  CheckWGCNAName(seurat_obj, wgcna_name)

  # get the WGCNA genes:
  params <- GetWGCNAParams(seurat_obj, wgcna_name)
  gene_names <- GetWGCNAGenes(seurat_obj, wgcna_name)

  s_obj <- seurat_obj

  # get assay
  if(is.null(assay)){
    assay <- DefaultAssay(s_obj)
    warning(paste0('assay not specified, trying to use assay ', assay))
  }

  # get the different groups present if not specified by the user:
  if(is.null(multi_groups)){
    multi_groups <- as.character(unique(s_obj@meta.data[[multi.group.by]]))
  } else{
    seurat_groups <- as.character(unique(s_obj@meta.data[[multi.group.by]]))
    if(sum(multi_groups %in% seurat_groups) != length(multi_groups)){
      stop('Some or all groups specified in multi_groups not found in seurat_obj@meta.data[,multi.group.by]')
    }
  }

  # was a matrix supplied?
  if(is.null(mat)){

    # use metacells or whole seurat object?
    if(use_metacells){
      s_obj <- GetMetacellObject(seurat_obj, wgcna_name)
    } else{
      s_obj <- seurat_obj
    }

    # get the datExpr for each group
    datExpr_list <- lapply(multi_groups, function(cur_group){
      cur_datExpr <- SetDatExpr(
        seurat_obj,
        group_name = group_name,
        group.by = group.by,
        multi.group.by = multi.group.by,
        multi_group_name = cur_group,
        return_seurat = FALSE,
        use_metacells = use_metacells,
        wgcna_name = wgcna_name,
        assay = assay,
        slot = slot,
        layer = layer
      )
      as.matrix(cur_datExpr)
    })

  } else{
    sample_groups <- do.call(rbind, strsplit(rownames(mat), ':'))[,mat_group_delim]
    datExpr_list <- list()
    for(cur_group in multi_groups){
      cur_datExpr <- as.data.frame(mat[which(sample_groups == cur_group),])
      datExpr_list[[cur_group]]<- cur_datExpr
    }
  }

  # convert to multiExpr, get good genes:
  multiExpr <- WGCNA::list2multiData(datExpr_list)

  # Exclude Dataset with less than 100 metacells
  metacell_num <- unlist(lapply(1:length(multiExpr), function(i) {
    return(dim(multiExpr[[i]][['data']])[1])}))
  valid_dataset <- metacell_num > 100
  multiExpr <- multiExpr[valid_dataset]
  multi_groups <- multi_groups[valid_dataset]

  genes_use <- WGCNA::goodGenesMS(multiExpr)
  gene_names <- gene_names[genes_use]

  # subset the multiExpr by the good genes::
  datExpr_list <- lapply(1:length(multiExpr), function(i){
    multiExpr[[i]]$data[,genes_use]
  })
  multiExpr <- WGCNA::list2multiData(datExpr_list)
  names(multiExpr) <- multi_groups

  # update the WGCNA gene list:
  seurat_obj <- SetWGCNAGenes(seurat_obj, gene_names, wgcna_name)

  # set the multiExpr in the Seurat object
  seurat_obj@misc[[wgcna_name]]$multiExpr <- multiExpr
  seurat_obj
}

object <- readRDS(input_path("dataset_reannot/adult_ctx_reannot_scale_metacell.rds"))
group <- "L5/6 IT Car3"
object <- SetupForWGCNA(object, gene_select = "fraction", fraction = 0.05,
                       wgcna_name = group, metacell_location = "adultCTX_consensus")
meta <- object@misc$adultCTX_consensus$wgcna_metacell_obj@meta.data
datasets <- unique(meta$Dataset[meta$Class == group])
object <- SetMultiExpr_custom(object, group_name = group, group.by = "Class",
                             multi.group.by = "Dataset", multi_groups = datasets)
object <- TestSoftPowersConsensus(object)
power_tables <- GetPowerTable(object) %>% group_split(group)
powers <- sapply(power_tables, function(tab) {
  candidates <- tab$Power[tab$SFT.R.sq >= 0.8 & tab$Power > 3]
  if (length(candidates)) min(candidates) else Inf
})
valid <- is.finite(powers)
object@misc[[group]]$multiExpr <- object@misc[[group]]$multiExpr[valid]
network_dir <- dirname(result_path("dataset_reannot/TOM/placeholder"))
previous_dir <- getwd()
setwd(dirname(network_dir))
object <- ConstructNetwork(object, soft_power = powers[valid], consensus = TRUE,
                           tom_name = "L56 IT Car3")
setwd(previous_dir)
object <- ModuleEigengenes(object, group.by.vars = "Dataset", wgcna_name = group)
object <- ModuleConnectivity(object, group.by = "Class", group_name = group, wgcna_name = group)
object <- ResetModuleNames(object, new_name = paste0(group, "-M"), wgcna_name = group)
saveRDS(object@misc, result_path("dataset_reannot/hdWGCNA_results/L56 IT Car3_hdWGCNA.rds"))
writeLines(capture.output(sessionInfo()), result_path("derived_network/fit_sessionInfo.txt"))

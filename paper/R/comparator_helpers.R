# SPDX-License-Identifier: GPL-2.0-or-later
# Adapted from VAM 1.1.0, Copyright Dartmouth College; see ../licenses/GPL-2.0.txt.
# VAM adapter used in the published analyses; compatible with Seurat v5.
VAM_Seurat <- function (seurat.data, gene.set.collection,
                        center = FALSE, gamma = TRUE) {
  # Extract normalized data expression
  normalized.counts = seurat.data@assays$RNA@layers$data
  colnames(normalized.counts) = colnames(seurat.data)

  # Estimate technical variation and assign binary weights
  tech.var.prop = getTechVarPropV5(seurat.data)
  names(tech.var.prop) = rownames(seurat.data)
  gene.weights = rep(1, nrow(normalized.counts))
  names(gene.weights) = rownames(seurat.data)

  # Transpose
  gene.expr = Matrix::t(normalized.counts)
  rm(normalized.counts)
  p = ncol(gene.expr)
  n = nrow(gene.expr)

  # Extract information
  cell.ids = rownames(gene.expr)
  num.sets = length(gene.set.collection)
  set.names = names(gene.set.collection)
  gene.ids = colnames(gene.expr)
  set.sizes = unlist(lapply(gene.set.collection, length))
  min.set.size = min(set.sizes)
  median.set.size = median(set.sizes)
  results = list()
  results$distance.sq = matrix(0, nrow = n, ncol = num.sets,
                               dimnames = list(cell.ids, set.names))
  results$cdf.value = matrix(0, nrow = n, ncol = num.sets,
                             dimnames = list(cell.ids, set.names))
  message("Computing VAM distances for ", num.sets, " gene sets, ",
          n, " cells and ", p, " genes.")
  message("Min set size: ", min.set.size, ", median size: ",
          median.set.size)

  pb <- progress_bar$new(total = num.sets, format = "  [:bar] :percent :elapsed")
  for (i in 1:num.sets) {
    set.members = gene.set.collection[[i]]
    set.size = set.sizes[i]
    set.exprs = gene.expr[, set.members]
    set.weights = gene.weights[set.members]
    names(tech.var.prop) = colnames(gene.expr)
    vam.results = vam(gene.expr = set.exprs, tech.var.prop = tech.var.prop[set.members],
                      gene.weights = set.weights, center = center,
                      gamma = gamma)

    results$distance.sq[, i] = vam.results$distance.sq
    results$cdf.value[, i] = vam.results$cdf.value
    pb$tick()
  }
  return(results)
}
getTechVarPropV5 <- function (seurat.data)
{
  if (!is(seurat.data@assays$RNA, "Assay5")) {
    stop("Trying to call Assay5 logic on non-V5 object!")
  }
  p = nrow(seurat.data@assays$RNA@layers$data)
  meta.data.cols = colnames(seurat.data@assays$RNA@meta.data)
  if (length(meta.data.cols) <= 3 | meta.data.cols[2] != "vf_vst_counts_variance" |
      meta.data.cols[3] != "vf_vst_counts_variance.expected") {
    message("Did not find vst variance decomposition, setting technical variance proportion to 1")
    return(rep(1, p))
  }
  tech.var.prop = seurat.data@assays$RNA@meta.data[, 3]/seurat.data@assays$RNA@meta.data[,
                                                                                         2]
  tech.var.prop[which(is.nan(tech.var.prop))] = 1
  return(tech.var.prop)
}

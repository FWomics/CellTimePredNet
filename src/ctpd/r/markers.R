args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L, args[1] == "markers")
out <- normalizePath(args[2], mustWork = TRUE)
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
  library(hdf5r)
})
cfg <- fromJSON(file.path(out, "config.json"))
cells <- read.delim(file.path(out, "cells.tsv"), colClasses = "character", na.strings = NULL)
features <- read.delim(file.path(out, "features.tsv"), colClasses = "character", na.strings = NULL)
file <- H5File$new(file.path(out, "expression.h5"), mode = "r")
expression <- new("dgCMatrix", i = as.integer(file[["indices"]][]),
                  p = as.integer(file[["indptr"]][]), x = as.numeric(file[["data"]][]),
                  Dim = as.integer(file[["shape"]][]))
file$close_all()
stopifnot(identical(dim(expression), c(nrow(features), nrow(cells))))
# Internal IDs avoid Seurat rewriting underscores/pipes in supplied feature IDs.
feature_ids <- paste0("feature", seq_len(nrow(features)))
dimnames(expression) <- list(feature_ids, paste0("cell", seq_len(nrow(cells))))
assay <- CreateAssayObject(data = expression)
object <- CreateSeuratObject(counts = assay)
Idents(object) <- factor(cells$group)
markers <- withCallingHandlers(
  FindAllMarkers(object, assay = "RNA", slot = "data", test.use = "wilcox",
                 min.pct = cfg$min_pct, logfc.threshold = cfg$logfc_threshold,
                 return.thresh = cfg$return_thresh, only.pos = TRUE,
                 mean.fxn = function(x) log2(Matrix::rowMeans(x) + 1),
                 fc.name = "avg_log2FC"),
  warning = function(w) {
    if (grepl("not performed|When testing", conditionMessage(w)))
      stop(conditionMessage(w), call. = FALSE)
  }
)
if (!nrow(markers)) {
  markers <- data.frame(p_val = numeric(), avg_log2FC = numeric(), pct.1 = numeric(),
                        pct.2 = numeric(), p_val_adj = numeric(), cluster = character(), gene = character())
} else {
  indices <- match(markers$gene, feature_ids)
  stopifnot(!anyNA(indices), !anyNA(markers),
            all(is.finite(markers$avg_log2FC)), all(is.finite(markers$p_val_adj)))
  markers$gene <- features$gene_id[indices]
}
markers$pct.diff <- markers$pct.1 - markers$pct.2
write.table(markers, file.path(out, "markers.tsv"), sep = "\t", quote = TRUE, row.names = FALSE)
write_json(list(seurat_version = as.character(packageVersion("Seurat")),
                tested_feature_universe = nrow(expression), groups = levels(Idents(object))),
           file.path(out, "seurat.json"), auto_unbox = TRUE, pretty = TRUE)
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))

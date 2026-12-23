args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
mode <- args[1]; out <- normalizePath(args[2], mustWork = TRUE)
script <- sub("^--file=", "", commandArgs()[grepl("^--file=", commandArgs())])
source(file.path(dirname(normalizePath(script)), "backend.R"))
suppressPackageStartupMessages({library(Matrix); library(jsonlite)})
cfg <- fromJSON(file.path(out, "config.json"))
cells <- read.delim(file.path(out, "cells.tsv"), stringsAsFactors = FALSE, check.names = FALSE)
write_tsv <- function(x, name) write.table(x, file.path(out, name), sep = "\t", quote = TRUE,
                                         row.names = FALSE, na = "NA")
stopifnot(!anyDuplicated(cells$barcode), nrow(cells) > 0)

if (mode == "gene_programs") {
  suppressPackageStartupMessages({library(monocle); library(hdf5r)})
  features <- read.delim(file.path(out, "features.tsv"), stringsAsFactors = FALSE)
  requested <- read.delim(file.path(out, "genes.tsv"), stringsAsFactors = FALSE)$gene_id
  file <- H5File$new(file.path(out, "counts.h5"), mode = "r")
  shape <- as.integer(file[["shape"]][])
  counts <- new("dgCMatrix", i = as.integer(file[["indices"]][]), p = as.integer(file[["indptr"]][]),
                x = as.numeric(file[["data"]][]), Dim = shape)
  file$close_all()
  stopifnot(identical(dim(counts), c(nrow(features), nrow(cells))),
            !anyDuplicated(features$gene_id), all(requested %in% features$gene_id))
  dimnames(counts) <- list(features$gene_id, cells$barcode)
  rownames(cells) <- cells$barcode
  cells$pseudotime2 <- cells$program_time
  cells$Pseudotime <- cells$pseudotime2
  rownames(features) <- features$gene_id
  fd <- data.frame(gene_short_name = features$symbol, row.names = features$gene_id)
  full <- newCellDataSet(counts, phenoData = new("AnnotatedDataFrame", data = cells),
                         featureData = new("AnnotatedDataFrame", data = fd), expressionFamily = negbinomial.size())
  full <- estimateSizeFactors(full)
  sf <- sizeFactors(full)
  stopifnot(all(is.finite(sf)), all(sf > 0))
  selected <- counts[requested, , drop = FALSE]
  cds <- newCellDataSet(selected, phenoData = new("AnnotatedDataFrame", data = cells),
                        featureData = new("AnnotatedDataFrame", data = fd[requested, , drop = FALSE]),
                        expressionFamily = negbinomial.size())
  sizeFactors(cds) <- sf
  cds <- estimateDispersions(cds, cores = 1, relative_expr = TRUE)
  write_tsv(dispersionTable(cds), "dispersion_estimates.tsv")
  candidate_ids <- requested
  time_qval_cutoff <- 0.001
  diff_test_res <- monocle::differentialGeneTest(
    cds, fullModelFormulaStr = "~sm.ns(pseudotime2)", cores = 1, relative_expr = TRUE)
  stopifnot(setequal(rownames(diff_test_res), candidate_ids))
  diff_test_res <- diff_test_res[candidate_ids, , drop = FALSE]
  saveRDS(diff_test_res, file.path(out, "diff_test_res.rds"))
  write_tsv(data.frame(gene_id = candidate_ids, diff_test_res, row.names = NULL), "diff_test_res.tsv")
  keep <- !is.na(diff_test_res$status) & diff_test_res$status == "OK" &
          is.finite(diff_test_res$qval) & diff_test_res$qval < time_qval_cutoff
  selection <- data.frame(gene_id = candidate_ids, symbol = features[candidate_ids, "symbol"],
                           status = diff_test_res$status, pval = diff_test_res$pval,
                           qval = diff_test_res$qval, selected = keep)
  write_tsv(selection, "time_gene_selection.tsv")
  write_tsv(selection[keep, , drop = FALSE], "time_significant_genes.tsv")
  message("Time test: ", sum(keep), "/", length(keep), " candidates pass qval < ", time_qval_cutoff)
  required <- if (cfg$method == "time_center") 1L else cfg$n_programs + as.integer(cfg$method == "kmeans")
  if (sum(keep) < required)
    stop("Fewer than required time-significant genes for ", cfg$method,
         "; inspect diff_test_res.tsv and explicitly revise n_programs or candidates.")
  requested <- candidate_ids[keep]
  cds <- cds[requested, ]
  selected <- selected[requested, , drop = FALSE]
  grid <- seq(0, 1, length.out = cfg$n_fit_points)
  fitted <- fit_gene_trends(cds, new_data = data.frame(Pseudotime = grid),
                             trend_formula = "~sm.ns(Pseudotime, df=3)")
  invalid <- !apply(fitted, 1, function(x) all(is.finite(x)) && all(x >= 0) && sd(log10(x + 1)) > 0)
  write_tsv(data.frame(gene_id = requested[invalid], reason = rep("invalid or constant fitted trend", sum(invalid))), "invalid_genes.tsv")
  if (any(invalid)) stop("Invalid selected trends; see invalid_genes.tsv. No genes were silently removed.")
  z <- t(scale(t(log10(fitted + 1))))
  display_bin <- pmin(cfg$n_display_bins, floor(cells$program_time * cfg$n_display_bins) + 1L)
  n_bin <- tabulate(display_bin, nbins = cfg$n_display_bins)
  if (any(n_bin == 0L)) stop("Empty observed display bins; explicitly choose a smaller n_display_bins.")
  design <- sparseMatrix(i = seq_len(nrow(cells)), j = display_bin, x = 1,
                          dims = c(nrow(cells), cfg$n_display_bins))
  relative <- selected %*% Diagonal(x = 1 / sf)
  relative@x <- log10(relative@x + 1)
  observed <- sweep(as.matrix(relative %*% design), 2, n_bin, "/")
  if (any(apply(observed, 1, sd) == 0)) stop("Constant observed gene profiles; choose another gene set or display grid.")
  observed_z <- t(scale(t(observed)))
  grouping <- cluster_gene_programs(z, grid, method = cfg$method, n_programs = cfg$n_programs,
                                      random_state = cfg$random_state, n_init = cfg$n_init)
  program <- grouping$program
  display_order <- grouping$display_order
  n_programs <- length(unique(program[!is.na(program)]))
  members <- data.frame(gene_id = requested, symbol = features[requested, "symbol"],
                         raw_cluster = grouping$raw_cluster, program = program,
                         positive_z_center = grouping$center, peak_time = grouping$peak,
                         display_row = match(seq_along(requested), display_order))
  write_tsv(members[display_order, ], "gene_order.tsv")
  go <- data.frame(program = integer(), ID = character(), Description = character(), p.adjust = numeric())
  if (n_programs > 0L && !is.null(cfg$orgdb)) {
    if (!requireNamespace("clusterProfiler", quietly = TRUE) || !requireNamespace(cfg$orgdb, quietly = TRUE))
      stop("Install clusterProfiler and the explicitly selected OrgDb package.")
    db <- get(cfg$orgdb, envir = asNamespace(cfg$orgdb))
    valid_ids <- intersect(features$gene_id, AnnotationDbi::keys(db, keytype = cfg$gene_id_type))
    mapping <- if (length(valid_ids)) AnnotationDbi::select(db, keys = valid_ids,
                           keytype = cfg$gene_id_type, columns = "ENTREZID") else data.frame()
    if (!nrow(mapping)) write_tsv(data.frame(gene_id = features$gene_id, symbol = features$symbol,
                                             ENTREZID = rep(NA_character_, nrow(features))), "go_mapping.tsv")
    if (nrow(mapping)) {
      names(mapping)[1] <- "gene_id"
      mapping <- unique(mapping[!is.na(mapping$ENTREZID), c("gene_id", "ENTREZID")])
      write_tsv(merge(features, mapping, by = "gene_id", all.x = TRUE, sort = FALSE), "go_mapping.tsv")
      universe <- unique(mapping$ENTREZID)
      results <- lapply(seq_len(n_programs), function(i) {
        ids <- unique(mapping$ENTREZID[mapping$gene_id %in% requested[program == i]])
        fit <- clusterProfiler::enrichGO(gene = ids, universe = universe, OrgDb = db, keyType = "ENTREZID",
                  ont = "BP", pAdjustMethod = "BH", pvalueCutoff = 1, qvalueCutoff = 1, minGSSize = 10, maxGSSize = 500)
        if (is.null(fit) || !nrow(fit@result)) return(NULL)
        cbind(program = i, fit@result)
      })
      nonempty <- Filter(Negate(is.null), results)
      if (length(nonempty)) go <- do.call(rbind, nonempty)
    }
  }
  subtype <- NULL
  if (cfg$has_celltypes) {
    subtype <- unclass(table(factor(display_bin, levels = seq_len(cfg$n_display_bins)),
                              factor(cells$celltype, levels = sort(unique(cells$celltype), method = "radix"))))
    subtype <- subtype / rowSums(subtype)
  }
  state <- list(kind = mode, config = cfg, z = z, fitted = fitted, observed_z = observed_z,
                fit_grid = grid, observed_grid = (seq_len(cfg$n_display_bins) - .5) / cfg$n_display_bins,
                members = members, display_order = display_order, clustering_model = grouping$model,
                program = program, go = go, subtype_proportions = subtype,
                n_cells = nrow(cells), size_factors = sf,
                candidate_genes = candidate_ids, time_test_results = diff_test_res,
                time_test = list(formula = "~sm.ns(pseudotime2)", reduced_formula = "~1",
                                 qval_cutoff = time_qval_cutoff, n_candidates = length(candidate_ids),
                                 n_significant = length(requested)))
  if (n_programs > 0L) write_tsv(go, "GO_all.tsv")
  write_tsv(data.frame(barcode = cells$barcode, size_factor = sf, display_bin = display_bin), "expression_processing.tsv")
  write_tsv(data.frame(program = seq_len(n_programs), n_genes = tabulate(program, nbins = n_programs)), "program_summary.tsv")
} else if (mode == "modules") {
  n <- cfg$n_bins
  types <- sort(unique(cells$celltype), method = "radix")
  counts <- unclass(table(factor(cells$celltype, levels = types), factor(cells$bin, levels = seq_len(n))))
  mat <- t(scale(t(counts / rowSums(counts))))
  valid <- apply(mat, 1, function(x) all(is.finite(x)))
  profiles <- lapply(which(valid), function(i) density11_profile(as.numeric(mat[i, ]),
      max_gap = cfg$max_gap, window_bins = cfg$window_bins, z_threshold = cfg$z_threshold,
      minimum_local_fraction = cfg$minimum_local_fraction, minimum_width = cfg$minimum_width,
      minimum_region_fraction = cfg$minimum_region_fraction))
  names(profiles) <- types[valid]
  records <- lapply(names(profiles), function(type) {
    x <- profiles[[type]]$regions
    if (!nrow(x)) return(NULL)
    cbind(celltype = type, x)
  })
  nonempty <- Filter(Negate(is.null), records)
  regions <- if (length(nonempty)) do.call(rbind, nonempty) else
    data.frame(celltype = character(), region = character(), start_bin = integer(), end_bin = integer(), width_bins = integer())
  first <- vapply(types, function(type) {
    x <- regions$start_bin[regions$celltype == type]
    if (length(x)) min(x) else NA_integer_
  }, integer(1))
  status <- data.frame(celltype = types, finite_profile = valid, first_region_start = first,
                        detected = !is.na(first), reason = ifelse(!valid, "constant profile", ifelse(is.na(first), "no detected region", "detected")))
  write_tsv(status, "celltype_status.tsv")
  write_tsv(regions, "candidate_regions.tsv")
  stage_counts <- unclass(table(factor(cells$bin, levels = seq_len(n)), factor(cells$stage, levels = cfg$stage_order)))
  stopifnot(all(rowSums(stage_counts) > 0))
  proportions <- stage_counts / rowSums(stage_counts)
  threshold <- cfg$stage_threshold
  present <- which(proportions[, 2] >= threshold)
  if (!length(present)) stop("Second stage never reaches the appearance threshold.")
  positions <- min(present) - 1
  events <- paste(cfg$stage_order[2], "first >= threshold")
  k <- length(cfg$stage_order)
  peak_ends <- integer(k)
  peak_records <- list()
  if (k > 2L) for (stage in 2:(k - 1L)) {
    peak <- which(proportions[, stage] == max(proportions[, stage]))
    positions <- c(positions, median(peak) - .5)
    events <- c(events, paste(cfg$stage_order[stage], "peak"))
    peak_records[[length(peak_records) + 1L]] <- data.frame(
      stage = cfg$stage_order[stage], peak_bin = peak, median_peak_bin = median(peak))
    peak_ends[stage] <- max(peak)
  }
  previous <- k - 1L
  if (k == 2L) {
    peak <- which(proportions[, previous] == max(proportions[, previous]))
    peak_records[[length(peak_records) + 1L]] <- data.frame(
      stage = cfg$stage_order[previous], peak_bin = peak, median_peak_bin = median(peak))
    peak_ends[previous] <- max(peak)
  }
  write_tsv(do.call(rbind, peak_records), "module_stage_peaks.tsv")
  absent <- which(seq_len(n) > peak_ends[previous] & proportions[, previous] < threshold)
  if (!length(absent)) stop("Penultimate stage does not disappear after its peak.")
  positions <- c(positions, min(absent) - 1)
  events <- c(events, paste(cfg$stage_order[previous], "first < threshold after peak"))
  boundaries <- data.frame(event = events, bin_edge = positions, coordinate = positions / n)
  write_tsv(boundaries, "module_boundaries.tsv")
  if (any(diff(c(0, positions, n)) <= 0)) stop("Stage-event boundaries must be strictly increasing and interior.")
  edges <- c(0, positions, n)
  weights <- vapply(seq_len(length(edges) - 1L), function(i)
    pmax(0, pmin(seq_len(n), edges[i + 1L]) - pmax(seq_len(n) - 1L, edges[i])), numeric(n))
  stopifnot(all(abs(rowSums(weights) - 1) < 1e-12))
  scores <- sweep(mat[valid, , drop = FALSE] %*% weights, 2, colSums(weights), "/")
  assignment <- max.col(scores, ties.method = "first")
  overlaps <- list()
  if (nrow(regions)) for (i in seq_len(nrow(regions))) for (j in seq_len(ncol(weights))) {
    overlap <- max(0, min(regions$end_bin[i], edges[j + 1L]) - max(regions$start_bin[i] - 1L, edges[j]))
    if (overlap > 0) overlaps[[length(overlaps) + 1L]] <- data.frame(celltype = regions$celltype[i],
      region = regions$region[i], module = j, overlap_bins = overlap, region_fraction = overlap / regions$width_bins[i])
  }
  overlap <- if (length(overlaps)) do.call(rbind, overlaps) else data.frame(celltype = character(), module = integer())
  detected_order <- order(first, seq_along(first), na.last = NA)
  state <- list(kind = mode, config = cfg, mat = mat, profiles = profiles, regions = regions,
                status = status, display_order = detected_order, stage_proportions = proportions,
                module_edges = edges, module_boundaries = boundaries, module_scores = scores,
                assignment = setNames(assignment, types[valid]), region_overlap = overlap,
                n_cells = nrow(cells))
  write_tsv(overlap, "region_module_overlap.tsv")
  write_tsv(data.frame(celltype = types[valid], module = assignment, scores), "module_assignment.tsv")
  write_tsv(data.frame(bin = seq_len(n), proportions), "stage_proportions.tsv")
} else stop("Unknown analysis mode")
saveRDS(state, file.path(out, "state.rds"))
write_json(list(complete = TRUE, kind = mode, n_cells = nrow(cells), coordinate = cfg$coordinate,
                r_version = as.character(getRversion())), file.path(out, "analysis.json"), auto_unbox = TRUE, pretty = TRUE)

# Extracted from the existing gene-program renderer and density_local_enrichment.R.
# Predict each fitted model directly; Monocle responseMatrix rejects multi-label NB families.
fit_gene_trends <- function(cds, new_data, trend_formula) {
  result <- matrix(NA_real_, nrow(cds), nrow(new_data),
                   dimnames = list(rownames(cds), rownames(new_data)))
  for (i in seq_len(nrow(cds))) {
    model <- monocle::fitModel(cds[i, , drop = FALSE], modelFormulaStr = trend_formula,
                               relative_expr = TRUE, cores = 1)[[1L]]
    if (!is.null(model)) {
      prediction <- as.numeric(VGAM::predict(model, newdata = new_data, type = "response"))
      stopifnot(length(prediction) == nrow(new_data))
      result[i, ] <- prediction
    }
  }
  result
}

bin_proportion_annotation <- function(proportions, colors, n_heatmap_columns, height) {
  stopifnot(all(colnames(proportions) %in% names(colors)),
            all(abs(rowSums(proportions) - 1) < 1e-10))
  n_bins <- nrow(proportions)
  n_categories <- ncol(proportions)
  cumulative <- matrix(t(apply(proportions, 1, cumsum)), nrow = n_bins, ncol = n_categories)
  stopifnot(identical(dim(cumulative), dim(proportions)), all(abs(cumulative[, n_categories] - 1) < 1e-10))
  lower <- cbind(0, cumulative[, -n_categories, drop = FALSE])
  ComplexHeatmap::AnnotationFunction(which = "column", n = n_heatmap_columns,
    height = height, fun = function(index, k, n) {
      grid::grid.rect(x = rep((seq_len(n_bins) - 0.5) / n_bins, n_categories),
        y = as.vector((lower + cumulative) / 2), width = 1 / n_bins,
        height = as.vector(proportions), default.units = "npc",
        gp = grid::gpar(fill = rep(unname(colors[colnames(proportions)]), each = n_bins), col = NA))
      grid::grid.rect(gp = grid::gpar(fill = NA, col = "black"))
    })
}


density11_profile <- function(z, max_gap = 5L, window_bins = 11L, z_threshold = 0.5,
                              minimum_local_fraction = 7/11, minimum_width = 30L,
                              minimum_region_fraction = 0.6) {
  stopifnot(is.numeric(z), length(z) >= window_bins, all(is.finite(z)),
            length(max_gap) == 1L, is.finite(max_gap), max_gap >= 0, max_gap == floor(max_gap))
  windows <- lapply(seq_along(z), function(i) seq.int(max(1L, i - (window_bins - 1L)/2L), min(length(z), i + (window_bins - 1L)/2L)))
  trend <- vapply(windows, function(w) mean(z[w]), numeric(1))
  density <- vapply(windows, function(w) mean(z[w] > z_threshold), numeric(1))
  # At endpoints use the available bins and the same 7/11 fraction, without padding.
  active <- density >= minimum_local_fraction
  runs <- rle(active)
  ends <- cumsum(runs$lengths)
  starts <- ends - runs$lengths + 1L
  gaps <- which(!runs$values & runs$lengths <= max_gap &
                  starts > 1L & ends < length(z))
  for (j in gaps) active[starts[j]:ends[j]] <- TRUE
  runs <- rle(active)
  ends <- cumsum(runs$lengths)
  starts <- ends - runs$lengths + 1L
  keep <- which(runs$values & runs$lengths >= minimum_width)
  red_fraction <- vapply(keep, function(j) mean(z[starts[j]:ends[j]] > z_threshold), numeric(1))
  keep <- keep[red_fraction >= minimum_region_fraction]
  regions <- data.frame(region = sprintf("R%d", seq_along(keep)),
                        start_bin = starts[keep], end_bin = ends[keep],
                        width_bins = runs$lengths[keep])
  regions$local_peak_bin <- vapply(seq_len(nrow(regions)), function(j) {
    w <- seq.int(regions$start_bin[j], regions$end_bin[j])
    w[which.max(trend[w])]
  }, integer(1))
  regions$local_peak_z <- trend[regions$local_peak_bin]
  regions$red_fraction <- vapply(seq_len(nrow(regions)), function(j) {
    mean(z[regions$start_bin[j]:regions$end_bin[j]] > z_threshold)
  }, numeric(1))
  list(trend = trend, regions = regions)
}


cluster_gene_programs <- function(z, grid, method = "kmeans", n_programs = 5L,
                                  random_state = 44L, n_init = 50L) {
  stopifnot(method %in% c("kmeans", "ward", "time_center"), is.matrix(z), nrow(z) > 0,
            ncol(z) == length(grid), all(is.finite(z)), !is.null(rownames(z)),
            !anyDuplicated(rownames(z)), all(diff(grid) > 0), all(rowSums(pmax(z, 0)) > 0))
  ids <- rownames(z)
  center <- as.numeric(pmax(z, 0) %*% grid) / rowSums(pmax(z, 0))
  peak <- grid[max.col(z, ties.method = "first")]
  raw <- program <- rep(NA_integer_, nrow(z))
  model <- NULL
  if (method != "time_center") {
    stopifnot(length(n_programs) == 1L, is.finite(n_programs), n_programs == floor(n_programs),
              n_programs >= 2L, n_programs <= nrow(z))
    # Stable input order makes seeded clustering independent of the caller's gene-list order.
    sorted <- order(ids, method = "radix")
    input <- z[sorted, , drop = FALSE]
    if (method == "ward") {
      model <- hclust(dist(input), method = "ward.D2")
      labels <- cutree(model, k = n_programs)
    } else {
      if (n_programs >= nrow(z)) stop("kmeans requires fewer programs than fitted genes.")
      stopifnot(length(n_init) == 1L, n_init >= 1L, n_init == floor(n_init),
                length(random_state) == 1L, is.finite(random_state), random_state >= 0,
                random_state <= .Machine$integer.max, random_state == floor(random_state))
      set.seed(random_state)
      model <- kmeans(input, centers = n_programs, nstart = n_init, iter.max = 100L,
                      algorithm = "Hartigan-Wong")
      if (model$ifault != 0L) stop("kmeans did not converge; revise n_programs or the input trends.")
      labels <- model$cluster
    }
    raw[sorted] <- labels
    centers <- tapply(center, raw, mean)
    group_order <- as.integer(names(centers)[order(centers, as.integer(names(centers)))])
    program <- match(raw, group_order)
    display_order <- order(program, center, peak, ids, method = "radix")
  } else {
    display_order <- order(center, peak, ids, method = "radix")
  }
  list(program = program, raw_cluster = raw, center = center, peak = peak,
       display_order = display_order, model = model)
}

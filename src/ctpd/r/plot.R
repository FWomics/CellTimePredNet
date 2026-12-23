args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
mode <- args[1]; out <- normalizePath(args[2], mustWork = TRUE)
script <- sub("^--file=", "", commandArgs()[grepl("^--file=", commandArgs())])
source(file.path(dirname(normalizePath(script)), "backend.R"))
suppressPackageStartupMessages({library(ComplexHeatmap); library(circlize); library(grid); library(jsonlite)})
cfg <- fromJSON(file.path(out, "plot_config.json"))
state <- readRDS(cfg$state)
sort_only <- identical(state$config$method, "time_center")
candidates_only <- identical(mode, "gene_program_candidates")
if (candidates_only) mode <- "gene_programs"
stopifnot(identical(state$kind, mode))
if (candidates_only && sort_only) stop("Candidate numbers require clustered gene programs")
if (mode == "gene_programs" && !sort_only) {
  gene_candidates <- do.call(rbind, lapply(seq_len(state$config$n_programs), function(p) {
    rows <- state$display_order[state$program[state$display_order] == p]
    mean_trend <- colMeans(state$z[rows, , drop = FALSE])
    correlations <- if (sd(mean_trend) == 0) rep(NA_real_, length(rows)) else
      as.numeric(cor(t(state$z[rows, , drop = FALSE]), mean_trend))
    ranked <- order(-correlations, state$members$gene_id[rows], method = "radix", na.last = TRUE)
    data.frame(program = p, number = seq_along(rows), gene_id = state$members$gene_id[rows][ranked],
               symbol = state$members$symbol[rows][ranked], correlation = correlations[ranked],
               default = seq_along(rows) <= 5L & is.finite(correlations[ranked]))
  }))
  go_candidates <- state$go[state$go$p.adjust < .05, , drop = FALSE]
  go_candidates <- go_candidates[order(go_candidates$program, go_candidates$p.adjust, go_candidates$ID), , drop = FALSE]
  go_candidates$number <- integer(nrow(go_candidates))
  for (p in seq_len(state$config$n_programs)) {
    rows <- which(go_candidates$program == p)
    go_candidates$number[rows] <- seq_along(rows)
  }
  if (!"Count" %in% names(go_candidates)) go_candidates$Count <- integer(nrow(go_candidates))
  go_candidates$default <- go_candidates$number <= cfg$n_go_terms
  write.table(gene_candidates, file.path(out, "gene_candidates.tsv"), sep = "\t", quote = TRUE, row.names = FALSE)
  write.table(go_candidates, file.path(out, "GO_candidates.tsv"), sep = "\t", quote = TRUE, row.names = FALSE)
  if (candidates_only) quit(save = "no", status = 0)
  select_additions <- function(candidates, selection, parameter) {
    selected <- integer()
    for (p in names(selection)) {
      rows <- which(candidates$program == as.integer(p))
      numbers <- unlist(selection[[p]])
      if (any(!numbers %in% candidates$number[rows]))
        stop(parameter, ": unknown candidate number for program ", p, "; inspect the candidate table")
      selected <- c(selected, rows[match(numbers, candidates$number[rows])])
    }
    unique(selected)
  }
  added_genes <- select_additions(gene_candidates, cfg$add_gene_numbers, "add_gene_numbers")
  added_go <- select_additions(go_candidates, cfg$add_go_numbers, "add_go_numbers")
  default_genes <- if (length(cfg$mark_genes)) which(
    gene_candidates$gene_id %in% cfg$mark_genes | gene_candidates$symbol %in% cfg$mark_genes) else
    which(gene_candidates$default)
  if (!length(cfg$mark_genes) && any(!is.finite(gene_candidates$correlation)))
    warning("Constant program mean: automatic labels skipped for affected programs; numbered additions remain available", call. = FALSE)
  gene_labels <- gene_candidates[unique(c(default_genes, added_genes)), , drop = FALSE]
  write.table(gene_labels, file.path(out, "gene_labels.tsv"), sep = "\t", quote = TRUE, row.names = FALSE)
  displayed_go <- go_candidates[unique(c(which(go_candidates$default), added_go)), , drop = FALSE]
}
stopifnot(cfg$width_mm > 0)
stages <- state$config$stage_order
stage_colors <- if (is.null(cfg$stage_colors)) {
  setNames(grDevices::hcl.colors(length(stages), "Set 2"), stages)
} else {
  supplied <- unlist(cfg$stage_colors)
  if (!setequal(names(supplied), stages)) stop("stage_colors must cover exactly the saved stage names")
  supplied[stages]
}
grDevices::col2rgb(stage_colors)
cfg$stage_colors <- as.list(stage_colors)
if (mode == "gene_programs") {
  if (!is.null(state$subtype_proportions)) {
    celltypes <- colnames(state$subtype_proportions)
    subtype_colors <- if (is.null(cfg$celltype_colors)) {
      setNames(grDevices::hcl.colors(length(celltypes), "Set 2"), celltypes)
    } else {
      supplied <- unlist(cfg$celltype_colors)
      if (!setequal(names(supplied), celltypes)) stop("celltype_colors must cover exactly the saved cell types")
      supplied[celltypes]
    }
    grDevices::col2rgb(subtype_colors)
    cfg$celltype_colors <- as.list(subtype_colors)
  } else if (!is.null(cfg$celltype_colors)) stop("celltype_colors requires saved cell-type annotations")
  stage_centers <- (seq_along(stages) - .5) / length(stages)
  stage_boundaries <- seq_len(length(stages) - 1L) / length(stages)
  if (!sort_only) {
  displayed <- lapply(if (is.null(cfg$program_order)) seq_len(state$config$n_programs) else cfg$program_order, function(p) {
    displayed_go[displayed_go$program == p, , drop = FALSE]
  })
  write.table(do.call(rbind, displayed), file.path(out, "GO_displayed.tsv"), sep = "\t", quote = TRUE, row.names = FALSE)
  }
}
palette <- function(n) grDevices::hcl.colors(n, "Set 2")
font <- "Liberation Sans"

draw_programs <- function() {
  n_programs <- if (sort_only) 0L else state$config$n_programs
  program_order <- if (is.null(cfg$program_order)) seq_len(n_programs) else cfg$program_order
  colors <- colorRampPalette(c("#569ABE", "#8BC7E5", "#BEBABA", "#FAC0B0", "#F47E68"))(n_programs)
  members <- state$members
  order <- state$display_order
  if (!sort_only) order <- unlist(lapply(program_order, function(p) order[state$program[order] == p]))
  z <- state$z[order, , drop = FALSE]
  program <- if (sort_only) NULL else factor(state$program[order], levels = program_order)
  stage_track <- AnnotationFunction(which = "column", n = ncol(z), height = unit(10, "mm"),
      fun = function(index, k, m) {
        grid.rect(x = stage_centers, y = .2, width = 1 / length(stages), height = .4,
                  gp = gpar(fill = stage_colors, col = "white", lwd = .5))
        grid.text(stages, x = stage_centers, y = .72,
                  gp = gpar(fontsize = 8, fontfamily = font))
      })
  annotation <- HeatmapAnnotation(Stage = stage_track,
      annotation_name_gp = gpar(fontsize = 8, fontfamily = font))
  if (!is.null(state$subtype_proportions)) {
    proportions <- state$subtype_proportions
    annotation <- HeatmapAnnotation(Stage = stage_track, Subtypes = bin_proportion_annotation(proportions, subtype_colors,
                         ncol(z), unit(12, "mm")), annotation_name_gp = gpar(fontsize = 8, fontfamily = font))
  }
  marks <- which(members$gene_id[order] %in% cfg$mark_genes | members$symbol[order] %in% cfg$mark_genes)
  if (!length(cfg$mark_genes) && sort_only)
    marks <- unique(round(seq(1, nrow(z), length.out = min(10L, nrow(z)))))
  if (!sort_only) {
    marks <- which(members$gene_id[order] %in% gene_labels$gene_id)
  }
  right <- if (length(marks)) rowAnnotation(Genes = anno_mark(at = marks, labels = members$symbol[order][marks],
                          labels_gp = gpar(fontsize = 7, fontface = "italic", fontfamily = font))) else NULL
  grid.newpage()
  pushViewport(viewport(x = .025, y = .09, width = if (sort_only) .94 else .53, height = .85, just = c("left", "bottom")))
  ht <- Heatmap(pmin(pmax(z, -1), 1), name = "Scaled expression",
      col = colorRamp2(c(-1, 0, 1), c("#328D90", "#FFFFBF", "#C84C43")),
      cluster_rows = FALSE, cluster_columns = FALSE, row_split = program, cluster_row_slices = FALSE,
      show_row_names = FALSE, show_column_names = FALSE, row_title = NULL, row_gap = unit(0, "mm"),
      top_annotation = annotation, right_annotation = right,
      left_annotation = if (sort_only) NULL else rowAnnotation(Program = program, col = list(Program = setNames(colors, seq_len(n_programs))),
                        show_legend = FALSE, show_annotation_name = FALSE),
      use_raster = TRUE, raster_device = "png", border = TRUE,
      heatmap_legend_param = list(direction = "horizontal", title_gp = gpar(fontfamily = font, fontsize = 8)),
      column_title = if (sort_only) "Stage-aligned progression | time-center order (no clustering)" else "Stage-aligned progression (equal-width stages)", column_title_gp = gpar(fontfamily = font, fontsize = 9))
  legends <- if (is.null(state$subtype_proportions)) list() else list(Legend(title = "Subtypes",
      labels = names(subtype_colors), legend_gp = gpar(fill = subtype_colors),
      labels_gp = gpar(fontsize = 7, fontfamily = font), title_gp = gpar(fontsize = 8, fontfamily = font)))
  drawn <- draw(ht, newpage = FALSE, heatmap_legend_side = "bottom", annotation_legend_side = "right",
                  annotation_legend_list = legends)
  stopifnot(identical(unname(unlist(row_order(drawn))), seq_len(nrow(z))))
  for (p in seq_len(if (sort_only) 1L else n_programs)) {
    decorate_heatmap_body("Scaled expression", {
      grid.segments(x0 = stage_boundaries, x1 = stage_boundaries, y0 = 0, y1 = 1,
                    gp = gpar(col = "#666666", lty = 2, lwd = .5))
    }, slice = p)
  }
  popViewport()
  if (sort_only) {
    grid.text("Genes ordered by positive-Z time center; no program assignment or grouped GO.",
              x = .5, y = .035, gp = gpar(fontsize = 8, fontfamily = font))
    return(invisible(NULL))
  }
  for (position in seq_along(program_order)) {
    p <- program_order[position]
    bottom <- .09 + (n_programs - position) * .85 / n_programs
    pushViewport(viewport(x = .63, y = bottom, width = .345, height = .85 / n_programs,
                          just = c("left", "bottom")))
    grid.rect(gp = gpar(fill = NA, col = "#AAAAAA"))
    grid.rect(x = 0, width = .025, just = "left", gp = gpar(fill = colors[p], col = NA))
    rows <- which(state$program == p)
    grid.text(sprintf("Gene program %d (%d genes)", p, length(rows)), x = .04, y = .94,
               just = c("left", "top"), gp = gpar(fontsize = 9, fontface = "bold", fontfamily = font))
    observed <- state$observed_z[rows, , drop = FALSE]
    limits <- range(observed)
    if (diff(limits) == 0) limits <- limits + c(-1, 1)
    pushViewport(viewport(x = .055, y = .23, width = .29, height = .51,
                          just = c("left", "bottom"), xscale = c(0, 1), yscale = limits))
    grid.segments(x0 = stage_boundaries, x1 = stage_boundaries, y0 = 0, y1 = 1,
                  gp = gpar(col = "#BBBBBB", lty = 2, lwd = .5))
    for (i in seq_len(nrow(observed))) grid.lines(x = unit(state$observed_grid, "native"),
       y = unit(observed[i, ], "native"), gp = gpar(col = adjustcolor("#777777", .15), lwd = .4))
    smooth <- smooth.spline(state$observed_grid, colMeans(observed), spar = .6)
    grid.lines(x = unit(smooth$x, "native"), y = unit(smooth$y, "native"), gp = gpar(col = "#CF3037", lwd = 1.3))
    grid.segments(x0 = 0, x1 = 1, y0 = unit(-1, "mm"), y1 = unit(-1, "mm"), arrow = arrow(length = unit(1.5, "mm")), gp = gpar(lwd = .5))
    grid.rect(x = stage_centers, y = unit(-2.2, "mm"), width = 1 / length(stages), height = unit(1.2, "mm"),
              gp = gpar(fill = stage_colors, col = "white", lwd = .3))
    grid.text(stages, x = stage_centers, y = unit(-4.3, "mm"),
              gp = gpar(fontsize = 5.5, fontfamily = font))
    grid.text("Stage-aligned progression", x = .5, y = unit(-7.5, "mm"), gp = gpar(fontsize = 6, fontfamily = font))
    popViewport()
    go <- displayed_go[displayed_go$program == p, , drop = FALSE]
    if (nrow(go)) {
      scores <- -log10(pmax(go$p.adjust, .Machine$double.xmin))
      for (i in seq_len(nrow(go))) {
        spacing <- .57 / max(3L, nrow(go))
        ypos <- .785 - (i - .5) * spacing
        grid.rect(x = .39, y = ypos, width = .58 * scores[i] / max(scores), height = spacing * 16 / 19,
                   just = "left", gp = gpar(fill = colors[p], col = NA))
        stars <- if (go$p.adjust[i] < .001) "***" else if (go$p.adjust[i] < .01) "**" else "*"
        grid.text(paste(paste(strwrap(go$Description[i], width = 37), collapse = "\n"), stars),
                  x = .40, y = ypos, just = "left", gp = gpar(fontsize = 7, fontfamily = font))
      }
    } else grid.text(if (is.null(state$config$orgdb)) "GO not requested" else "No significant GO BP terms", x = .65, y = .5,
                       gp = gpar(fontsize = 7, fontfamily = font))
    popViewport()
  }
  grid.text(paste(strwrap("Grey: observed-bin gene Z-scores; red: smoothed mean (not a CI). GO: BH-adjusted P.", width = 58), collapse = "\n"),
             x = .63, y = .045, just = "left", gp = gpar(fontsize = 7, fontfamily = font))
}

draw_modules <- function() {
  selected <- state$display_order
  if (!length(selected)) stop("No detected cell types; see celltype_status.tsv. No empty heatmap is fabricated.")
  mat <- state$mat[selected, , drop = FALSE]
  colors <- stage_colors
  module_colors <- colorRampPalette(c("#66C2A5", "#8DA0CB", "#E6C75A", "#FC8D62", "#B85477"))(length(state$module_edges) - 1L)
  edges <- state$module_edges
  n <- state$config$n_bins
  top <- HeatmapAnnotation(
    `Time module` = AnnotationFunction(which = "column", n = n, height = unit(5, "mm"), fun = function(index, k, m) {
      grid.rect(x = (head(edges, -1) + tail(edges, -1)) / (2 * n), width = diff(edges) / n,
                  gp = gpar(fill = module_colors, col = NA))
      grid.text(paste0("M", seq_along(module_colors)), x = (head(edges, -1) + tail(edges, -1)) / (2 * n),
                  gp = gpar(fontsize = 8, fontfamily = font))
    }),
    `Stage proportion` = anno_barplot(state$stage_proportions, bar_width = 1, border = FALSE,
               height = unit(15, "mm"), gp = gpar(fill = colors[colnames(state$stage_proportions)], col = NA)),
    annotation_name_gp = gpar(fontsize = 8, fontfamily = font))
  ht <- draw(Heatmap(mat, name = "Z-score", cluster_rows = FALSE, cluster_columns = FALSE,
       show_column_names = FALSE, row_names_gp = gpar(fontsize = 8, fontfamily = font),
       top_annotation = top, col = colorRamp2(c(-2, 0, 2), c("#2C7BB6", "white", "#D7191C")),
       column_title = "Whole-cohort progression quantile bins", column_title_gp = gpar(fontsize = 10, fontfamily = font),
       border = TRUE, use_raster = TRUE, raster_device = "png"),
       annotation_legend_list = list(Legend(title = "Stage", labels = names(colors), legend_gp = gpar(fill = colors))))
  stopifnot(identical(unname(row_order(ht)), seq_len(nrow(mat))))
  decorate_heatmap_body("Z-score", {
    for (i in seq_len(nrow(state$regions))) {
      r <- state$regions[i, ]; row <- match(r$celltype, rownames(mat))
      grid.rect(x = (r$start_bin - 1 + r$end_bin) / (2 * n), y = (nrow(mat) - row + .5) / nrow(mat),
                   width = r$width_bins / n, height = .84 / nrow(mat), gp = gpar(fill = NA, col = "#222222", lwd = .8))
    }
    grid.segments(x0 = state$module_boundaries$coordinate, x1 = state$module_boundaries$coordinate,
                    y0 = 0, y1 = 1, gp = gpar(lty = 2, col = "#444444", lwd = .6))
  })
}

height <- cfg$height_mm
if (is.null(height)) height <- max(100, length(state$display_order) * 3 + 60)
if (mode == "gene_programs" && !sort_only && nrow(displayed_go))
  height <- height * max(1, max(table(displayed_go$program)) / 3)
stopifnot(is.finite(height), height > 0)
render <- if (mode == "gene_programs") draw_programs else draw_modules
ragg::agg_png(file.path(out, "figure.png"), width = cfg$width_mm, height = height, units = "mm", res = 300)
tryCatch(render(), finally = dev.off())
grDevices::cairo_pdf(file.path(out, "figure.pdf"), width = cfg$width_mm / 25.4, height = height / 25.4, family = font)
tryCatch(render(), finally = dev.off())
svglite::svglite(file.path(out, "figure.svg"), width = cfg$width_mm / 25.4, height = height / 25.4)
tryCatch(render(), finally = dev.off())
saveRDS(list(state = state, plotting = cfg, font = font), file.path(out, "figure_state.rds"))
write_json(list(complete = TRUE, kind = mode, width_mm = cfg$width_mm, height_mm = height),
            file.path(out, "figure.json"), auto_unbox = TRUE, pretty = TRUE)

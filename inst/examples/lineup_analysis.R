# ============================================================================
# faceR Example: Complete Lineup Analysis Workflow
# ============================================================================
#
# This script demonstrates how to use faceR to analyze face similarity
# in a police lineup context.
#
# Prerequisites:
#   1. Install faceR package
#   2. Run: faceR::install_faceR_python()
#   3. Have face images ready (one target, multiple foils)
#
# ============================================================================

library(faceR)
library(ggplot2)

# ============================================================================
# 1. SETUP AND CONFIGURATION
# ============================================================================

# Check Python dependencies are installed
check_python_deps()

# Configuration
MODEL <- "ArcFace"       # Best accuracy
DETECTOR <- "retinaface" # Best detection
METRIC <- "cosine"       # Recommended for ArcFace

# ============================================================================
# 2. DEFINE YOUR LINEUP
# ============================================================================

# Replace these with your actual image paths
target_image <- "path/to/target.jpg"
foil_images <- c(
  "path/to/foil1.jpg",
  "path/to/foil2.jpg",
  "path/to/foil3.jpg",
  "path/to/foil4.jpg",
  "path/to/foil5.jpg"
)

# Optional: Give meaningful names to foils
foil_names <- c("Foil_A", "Foil_B", "Foil_C", "Foil_D", "Foil_E")

# ============================================================================
# 3. VALIDATE IMAGES
# ============================================================================

cat("Validating images...\n")

# Check target
if (!file.exists(target_image)) {
  stop("Target image not found!")
}

if (!has_valid_face(target_image)) {
  warning("No face detected in target image!")
}

# Check foils
for (i in seq_along(foil_images)) {
  if (!file.exists(foil_images[i])) {
    warning(paste("Foil", i, "not found:", foil_images[i]))
  } else if (!has_valid_face(foil_images[i])) {
    warning(paste("No face detected in foil", i))
  }
}

cat("Validation complete.\n\n")

# ============================================================================
# 4. COMPUTE LINEUP SIMILARITY
# ============================================================================

cat("Computing lineup similarities...\n")

lineup_results <- lineup_similarity(
  target_path = target_image,
  foil_paths = foil_images,
  foil_names = foil_names,
  model = MODEL,
  metric = METRIC,
  detector = DETECTOR
)

# Print results
print(lineup_results)

# ============================================================================
# 5. ANALYZE RESULTS
# ============================================================================

cat("\n=== LINEUP FAIRNESS ANALYSIS ===\n\n")

# Get summary statistics
stats <- summary(lineup_results)

cat("Model:", stats$model, "\n")
cat("Metric:", stats$metric, "\n")
cat("Verification threshold:", round(stats$threshold, 3), "\n\n")

cat("Similarity Statistics:\n")
cat("  Mean similarity:", round(stats$mean_similarity, 3), "\n")
cat("  SD:", round(stats$sd_distance, 3), "(distance)\n")
cat("  Range:", round(1 - stats$max_distance, 3), "-", 
    round(1 - stats$min_distance, 3), "\n\n")

cat("Most similar foil:", stats$most_similar_foil, "\n")
cat("Least similar foil:", stats$least_similar_foil, "\n\n")

# Check for problematic foils
problematic <- lineup_results[lineup_results$verified == TRUE, ]
if (nrow(problematic) > 0) {
  cat("⚠️  WARNING: The following foils may be too similar to the target:\n")
  print(problematic[, c("foil_name", "similarity", "distance")])
  cat("\nThese foils might bias the lineup against the suspect.\n")
} else {
  cat("✓ No foils exceed the verification threshold.\n")
}

# ============================================================================
# 6. VISUALIZATIONS
# ============================================================================

# Plot 1: Bar chart of similarities
p1 <- plot_lineup_similarity(lineup_results)
print(p1)

# Save plot
ggsave("lineup_similarity.png", p1, width = 8, height = 6)
cat("\nSaved: lineup_similarity.png\n")

# Plot 2: Distance version
p2 <- plot_lineup_similarity(lineup_results, use_similarity = FALSE)
print(p2)

# ============================================================================
# 7. EMBEDDING SPACE VISUALIZATION (Optional)
# ============================================================================

cat("\nGenerating embedding space visualization...\n")

# Get embeddings for all faces
all_images <- c(target_image, foil_images)
all_labels <- c("TARGET", foil_names)

embeddings <- batch_embeddings(
  all_images,
  model = MODEL,
  detector = DETECTOR
)

# Plot embedding space (requires 'umap' package)
if (requireNamespace("umap", quietly = TRUE)) {
  p3 <- plot_embedding_space(
    embeddings,
    method = "umap",
    labels = all_labels,
    highlight = 1  # Highlight target
  )
  print(p3)
  ggsave("embedding_space.png", p3, width = 8, height = 8)
  cat("Saved: embedding_space.png\n")
} else {
  # Fallback to PCA
  p3 <- plot_embedding_space(
    embeddings,
    method = "pca",
    labels = all_labels,
    highlight = 1
  )
  print(p3)
}

# ============================================================================
# 8. PAIRWISE SIMILARITY MATRIX
# ============================================================================

cat("\nComputing pairwise similarity matrix...\n")

pairwise_mat <- lineup_pairwise_matrix(
  target_image,
  foil_images,
  model = MODEL,
  metric = METRIC
)

# Convert to similarity (1 - distance for cosine)
similarity_mat <- 1 - pairwise_mat

# Display matrix
cat("\nPairwise Similarity Matrix:\n")
print(round(similarity_mat, 3))

# Heatmap visualization
heatmap(
  similarity_mat,
  main = "Lineup Pairwise Similarities",
  col = colorRampPalette(c("navy", "white", "firebrick"))(100),
  margins = c(8, 8)
)

# ============================================================================
# 9. EXPORT RESULTS
# ============================================================================

# Save results to CSV
results_df <- as.data.frame(lineup_results)
results_df$target_image <- target_image
write.csv(results_df, "lineup_analysis_results.csv", row.names = FALSE)
cat("\nSaved: lineup_analysis_results.csv\n")

# Save embeddings for further analysis
saveRDS(embeddings, "lineup_embeddings.rds")
cat("Saved: lineup_embeddings.rds\n")

# ============================================================================
# 10. RECOMMENDATIONS
# ============================================================================

cat("\n=== RECOMMENDATIONS ===\n\n")

mean_sim <- mean(lineup_results$similarity, na.rm = TRUE)

if (mean_sim > 0.75) {
  cat("⚠️  High mean similarity (", round(mean_sim, 2), ").\n", sep = "")
  cat("   Consider selecting foils that are less similar to the target.\n")
} else if (mean_sim < 0.4) {
  cat("⚠️  Low mean similarity (", round(mean_sim, 2), ").\n", sep = "")
  cat("   The foils may be too dissimilar, making the target stand out.\n")
} else {
  cat("✓ Mean similarity (", round(mean_sim, 2), ") is in a reasonable range.\n", sep = "")
}

# Check variance
sim_sd <- sd(lineup_results$similarity, na.rm = TRUE)
if (sim_sd > 0.2) {
  cat("\n⚠️  High variance in foil similarities (SD = ", round(sim_sd, 2), ").\n", sep = "")
  cat("   Some foils may be much more similar than others.\n")
}

cat("\n=== ANALYSIS COMPLETE ===\n")

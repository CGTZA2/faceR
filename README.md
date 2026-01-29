# faceR: Deep Learning Face Similarity for Lineup Research

<!-- badges: start -->
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![R-CMD-check](https://github.com/yourusername/faceR/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/yourusername/faceR/actions/workflows/R-CMD-check.yaml)
<!-- badges: end -->

**faceR** provides state-of-the-art face similarity measurement for forensic psychology and eyewitness testimony research. It uses deep learning embeddings (ArcFace, FaceNet, etc.) to objectively measure how similar foil faces are to target faces in police lineups.

## Why faceR?

Traditional approaches to measuring face similarity (like those in `r4lineups`) often rely on:
- Raw pixel comparisons
- Simple PCA on flattened images
- Manual landmark distances

These methods don't capture how humans perceive facial similarity. **faceR** uses deep neural network embeddings that:

- ✅ Correlate strongly with human similarity judgments
- ✅ Are robust to lighting, pose, and expression variations  
- ✅ Don't require manual preprocessing or alignment
- ✅ Leverage models trained on millions of faces

## Installation

```r
# Install from GitHub (once available)
# devtools::install_github("yourusername/faceR")

# Or install locally
devtools::install("path/to/faceR")
```

### Python Dependencies

faceR requires Python with several packages. Install them with:
```r
library(faceR)
install_faceR_python()
```

Or manually via pip:
```bash
pip install deepface opencv-python numpy tf-keras mediapipe retina-face tensorflow
```

Verify installation:
```r
check_python_deps()
```

## Quick Start

### Basic Face Similarity

```r
library(faceR)

# Compare two faces
result <- face_similarity("target.jpg", "foil1.jpg")
print(result$similarity)  # 0 = different, 1 = identical
print(result$verified)    # TRUE if model thinks same person
```

### Analyze a Full Lineup

```r
# Define your lineup
target <- "suspect.jpg"
foils <- c("foil1.jpg", "foil2.jpg", "foil3.jpg", "foil4.jpg", "foil5.jpg")

# Compute similarities
lineup <- lineup_similarity(target, foils)
print(lineup)

# Visualize
plot_lineup_similarity(lineup)
```

### Extract Face Embeddings

```r
# Get the raw embedding vector (512 dimensions for ArcFace)
emb <- get_embedding("face.jpg", model = "ArcFace")
length(emb$embedding)  # 512

# Batch processing
all_faces <- list.files("faces/", pattern = "\\.jpg$", full.names = TRUE)
embeddings <- batch_embeddings(all_faces)
```

## Available Models

| Model | Embedding Dim | Accuracy (LFW) | Recommended Use |
|-------|---------------|----------------|-----------------|
| **ArcFace** | 512 | 99.83% | Best overall - use this |
| Facenet512 | 512 | 99.65% | Good alternative |
| Facenet | 128 | 99.63% | Lightweight option |
| VGG-Face | 4096 | 97.27% | Legacy compatibility |
| Dlib | 128 | ~99.0% | Lightweight |

```r
# See all available models
available_models()

# Use a specific model
result <- face_similarity("face1.jpg", "face2.jpg", model = "Facenet512")
```

## Similarity Metrics

For ArcFace and other angular-margin models, **cosine similarity** is recommended:

```r
# Cosine similarity (default, recommended)
face_similarity(img1, img2, metric = "cosine")

# Euclidean distance (alternative)
face_similarity(img1, img2, metric = "euclidean")
```

**Interpreting cosine similarity:**
- `1.0` = Identical faces
- `0.8-0.9` = Very similar (likely problematic for lineup)
- `0.5-0.7` = Moderate similarity (good foil range)
- `0.3-0.5` = Somewhat different
- `< 0.3` = Very different faces

## For Lineup Fairness Research

### Recommended Workflow

```r
library(faceR)

# 1. Load your lineup images
target <- "suspect.jpg"
foils <- paste0("foil", 1:5, ".jpg")

# 2. Verify all images have detectable faces
sapply(c(target, foils), has_valid_face)

# 3. Compute lineup similarities
lineup <- lineup_similarity(target, foils, model = "ArcFace")

# 4. Examine results
print(lineup)

# 5. Check for problematic foils (too similar)
lineup[lineup$verified == TRUE, ]  # These might bias the lineup

# 6. Get summary statistics
summary(lineup)

# 7. Visualize
plot_lineup_similarity(lineup)

# 8. Examine embedding space structure
all_faces <- c(target, foils)
embs <- batch_embeddings(all_faces)
plot_embedding_space(embs, 
                     labels = c("Target", paste0("F", 1:5)),
                     highlight = 1)  # Highlight target
```

### Pairwise Similarity Matrix

```r
# Get full pairwise similarity between all lineup members
mat <- lineup_pairwise_matrix(target, foils)

# Visualize as heatmap
heatmap(1 - mat, main = "Lineup Similarity Matrix")
```

## Face Landmarks

faceR also provides access to facial landmarks:

```r
# 5-point landmarks (eyes, nose, mouth)
lm5 <- get_key_landmarks("face.jpg")

# 468-point dense mesh (via MediaPipe)
mesh <- get_face_landmarks("face.jpg")
plot(mesh$landmarks[,1], -mesh$landmarks[,2], pch = ".", asp = 1)
```

## Technical Details

### How It Works

1. **Face Detection**: RetinaFace detects and localizes faces
2. **Face Alignment**: Detected faces are aligned using eye positions
3. **Embedding Extraction**: A deep CNN (ArcFace) maps the face to a 512-dimensional vector
4. **Similarity Computation**: Cosine similarity between embedding vectors

### Why ArcFace?

ArcFace uses **Additive Angular Margin Loss** during training, which:
- Creates well-separated clusters for different identities
- Makes cosine distance directly interpretable
- Achieves state-of-the-art accuracy on face recognition benchmarks

### Correlation with Human Perception

Research shows deep face embeddings correlate well with human similarity judgments:
- Strong correlation between embedding distance and perceived similarity
- Fine-tuned models (like PerFace) can achieve ~92% accuracy in matching human judgments
- Standard ArcFace achieves ~60-75% accuracy without fine-tuning

For highest fidelity to human perception, consider fine-tuning on human similarity ratings from your specific research context.

## Troubleshooting

### Python Not Found

```r
# Check Python configuration
reticulate::py_config()

# Point to specific Python
reticulate::use_python("/usr/bin/python3")
```

### Missing Packages

```r
# Check what's installed
check_python_deps()

# Install missing packages
install_faceR_python()
```

### Face Not Detected

```r
# Try a different detector
result <- face_similarity(img1, img2, detector = "mtcnn")

# Check if face is detectable
detect_faces("problem_image.jpg", detector = "retinaface")
```

### GPU Acceleration

```bash
# Install TensorFlow with GPU support
pip install tensorflow[and-cuda]
```

## References

Key papers behind the methodology:

- **ArcFace**: Deng et al. (2019). "ArcFace: Additive Angular Margin Loss for Deep Face Recognition." CVPR.
- **FaceNet**: Schroff et al. (2015). "FaceNet: A Unified Embedding for Face Recognition and Clustering." CVPR.
- **RetinaFace**: Deng et al. (2020). "RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild." CVPR.
- **Perceptual Similarity**: Sadovnik et al. (2018). "Finding your Lookalike: Measuring Face Similarity Rather than Face Identity." CVPR Workshop.

## Citation

If you use faceR in your research, please cite:

```bibtex
@software{faceR,
  title = {faceR: Deep Learning Face Similarity for Lineup Research},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/faceR}
}
```

## License

MIT License. See LICENSE file.

Note: The underlying models (ArcFace, FaceNet, etc.) have their own licenses. Please check the [DeepFace](https://github.com/serengil/deepface) and [InsightFace](https://github.com/deepinsight/insightface) repositories for details.

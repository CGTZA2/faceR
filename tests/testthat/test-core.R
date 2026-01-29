test_that("available_models returns expected models", {
  models <- available_models()
  expect_true("ArcFace" %in% models)
  expect_true("Facenet" %in% models)
  expect_true("VGG-Face" %in% models)
  expect_true(length(models) >= 8)
})

test_that("available_detectors returns expected detectors", {
  detectors <- available_detectors()
  expect_true("retinaface" %in% detectors)
  expect_true("mtcnn" %in% detectors)
  expect_true("opencv" %in% detectors)
})

test_that("cosine_to_similarity converts correctly", {
  expect_equal(cosine_to_similarity(0), 1)
  expect_equal(cosine_to_similarity(1), 0)
  expect_equal(cosine_to_similarity(0.5), 0.5)
  expect_equal(cosine_to_similarity(0.3), 0.7)
})

test_that("embedding_distance validates inputs", {
  # Different length embeddings should error
  expect_error(
    embedding_distance(1:10, 1:5, "cosine"),
    "same length"
  )
})

test_that("embedding_distance computes correctly", {
  # Test with simple vectors
  v1 <- c(1, 0, 0)
  v2 <- c(1, 0, 0)
  v3 <- c(0, 1, 0)
  
  # Identical vectors -> distance 0
  expect_equal(embedding_distance(v1, v2, "cosine"), 0)
  
  # Orthogonal vectors -> distance 1
  expect_equal(embedding_distance(v1, v3, "cosine"), 1)
  
  # Euclidean distance
  expect_equal(embedding_distance(v1, v3, "euclidean"), sqrt(2))
})

# Tests that require Python (skip if not available)
skip_if_no_python <- function() {
  if (!reticulate::py_available(initialize = FALSE)) {
    skip("Python not available")
  }
  if (!reticulate::py_module_available("deepface")) {
    skip("deepface not installed")
  }
}

test_that("check_python_deps runs without error", {
  skip_if_no_python()
  result <- check_python_deps(verbose = FALSE)
  expect_s3_class(result, "tbl_df")
  expect_true("package" %in% names(result))
  expect_true("installed" %in% names(result))
})

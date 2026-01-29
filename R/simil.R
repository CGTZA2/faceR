devtools::install()

library(faceR)
library(reticulate)



# Import deepface.DeepFace module
DeepFace <- import("deepface.DeepFace")
# Check verify exists
print(DeepFace$verify)

result <- DeepFace$verify(
  img1_path = "nwmf0069.JPG",
  img2_path = "nwmf0070.JPG"
)

print(result)

# Now try
# Define face_similarity locally to bypass the package error
face_similarity <- function(img1, img2) {
  DeepFace$verify(img1_path = img1, img2_path = img2)
}

result <- face_similarity("nwmf0069.JPG", "nwmf0070.JPG")
result$similarity
result$distance
print(result)
lineup_similarity("nwmf0069.JPG", c("nwmf0070.JPG", "nwmf0056.JPG", "nwmf0079.JPG", "nwmf0085.JPG", "nwmf0093.JPG"))

print(lineup)
plot_lineup_similarity(lineup)

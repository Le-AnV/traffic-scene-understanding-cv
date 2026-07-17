const form = document.getElementById("upload-form");
const status = document.getElementById("status");
const originalImage = document.getElementById("original-image");
const segmentationImage = document.getElementById("segmentation-image");
const depthImage = document.getElementById("depth-image");
const fusionImage = document.getElementById("fusion-image");

function clearResults() {
  [originalImage, segmentationImage, depthImage, fusionImage].forEach(
    (element) => {
      element.classList.add("d-none");
      element.removeAttribute("src");
    },
  );
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fileInput = document.getElementById("media-file");
  const file = fileInput.files[0];

  if (!file) {
    clearResults();
    status.className = "alert alert-warning";
    status.textContent = "Please choose an image first.";
    status.classList.remove("d-none");
    return;
  }

  const isVideo = false; // Only support images now
  const formData = new FormData();
  formData.append("file", file);

  clearResults();
  status.className = "alert alert-info";
  status.textContent = "Processing image...";
  status.classList.remove("d-none");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed");
    }

    // Only display image results
    originalImage.src = URL.createObjectURL(file);
    originalImage.classList.remove("d-none");

    // Display the results
    segmentationImage.src = data.outputs.segmentation;
    depthImage.src = data.outputs.depth;
    fusionImage.src = data.outputs.fusion;
    [segmentationImage, depthImage, fusionImage].forEach((element) => {
      element.classList.remove("d-none");
    });

    status.className = "alert alert-success";
    status.textContent = "Inference completed successfully.";
  } catch (error) {
    clearResults();
    status.className = "alert alert-danger";
    status.textContent = error.message;
  }
});

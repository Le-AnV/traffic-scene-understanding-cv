const form = document.getElementById("upload-form");
const status = document.getElementById("status");
const originalImage = document.getElementById("original-image");
const segmentationImage = document.getElementById("segmentation-image");
const depthImage = document.getElementById("depth-image");
const fusionImage = document.getElementById("fusion-image");
const objectList = document.getElementById("object-list");

function clearResults() {
  [originalImage, segmentationImage, depthImage, fusionImage].forEach((img) => {
    img.classList.add("d-none");
    img.removeAttribute("src");
  });
  objectList.innerHTML = "";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fileInput = document.getElementById("image-file");
  const file = fileInput.files[0];

  if (!file) {
    clearResults();
    status.className = "alert alert-warning";
    status.textContent = "Please choose an image first.";
    status.classList.remove("d-none");
    return;
  }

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

    originalImage.src = data.image_url;
    segmentationImage.src = data.outputs.segmentation;
    depthImage.src = data.outputs.depth;
    fusionImage.src = data.outputs.fusion || data.outputs.summary;

    [originalImage, segmentationImage, depthImage, fusionImage].forEach(
      (img) => {
        img.classList.remove("d-none");
      },
    );

    objectList.innerHTML = "";
    if (data.object_distances.length) {
      for (const item of data.object_distances) {
        const li = document.createElement("li");
        const isNear = String(item.distance_label || "")
          .toLowerCase()
          .includes("near");
        li.className = `mb-2 ${isNear ? "near-item" : ""}`.trim();
        li.textContent = `${item.display_label} · ${item.distance_label} · median depth ${item.median_depth.toFixed(3)}`;
        objectList.appendChild(li);
      }
    } else {
      const li = document.createElement("li");
      li.textContent = "No significant objects detected.";
      objectList.appendChild(li);
    }

    status.className = "alert alert-success";
    status.textContent = "Inference completed successfully.";
  } catch (error) {
    clearResults();
    status.className = "alert alert-danger";
    status.textContent = error.message;
  }
});

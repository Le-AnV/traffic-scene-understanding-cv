const form = document.getElementById("upload-form");
const submitBtn = document.getElementById("submit-btn");
const statusBanner = document.getElementById("status");
const originalImage = document.getElementById("original-image");
const segmentationImage = document.getElementById("segmentation-image");
const depthImage = document.getElementById("depth-image");
const fusionImage = document.getElementById("fusion-image");
const latencyBadge = document.getElementById("latency-badge");
const objectsCardRow = document.getElementById("objects-card-row");
const objectCountBadge = document.getElementById("object-count-badge");
const objectsEmptyState = document.getElementById("objects-empty-state");
const objectTableWrapper = document.getElementById("object-table-wrapper");
const objectDistancesBody = document.getElementById("object-distances-body");

let currentPreviewUrl = null;

function clearResults() {
  if (currentPreviewUrl) {
    URL.revokeObjectURL(currentPreviewUrl);
    currentPreviewUrl = null;
  }

  [originalImage, segmentationImage, depthImage, fusionImage].forEach(
    (element) => {
      element.classList.add("d-none");
      element.removeAttribute("src");
    },
  );

  latencyBadge.classList.add("d-none");
  latencyBadge.textContent = "";

  objectsCardRow.classList.add("d-none");
  objectsEmptyState.classList.add("d-none");
  objectTableWrapper.classList.add("d-none");
  objectDistancesBody.replaceChildren();
  objectCountBadge.textContent = "0 objects";
}

function capitalize(value) {
  if (!value) {
    return "";
  }
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function createDistanceBadge(distanceLabel) {
  const normalized = String(distanceLabel || "unknown").toLowerCase();
  const badge = document.createElement("span");
  badge.className = "distance-badge";

  if (normalized === "near") {
    badge.classList.add("distance-badge--near");
  } else if (normalized === "medium") {
    badge.classList.add("distance-badge--medium");
  } else {
    badge.classList.add("distance-badge--far");
  }

  badge.textContent = capitalize(normalized);
  return badge;
}

function renderObjectDistances(items) {
  const objects = Array.isArray(items) ? items : [];
  objectDistancesBody.replaceChildren();

  const count = objects.length;
  objectCountBadge.textContent = `${count} ${count === 1 ? "object" : "objects"}`;
  objectsCardRow.classList.remove("d-none");

  if (count === 0) {
    objectsEmptyState.classList.remove("d-none");
    objectTableWrapper.classList.add("d-none");
    return;
  }

  objectsEmptyState.classList.add("d-none");
  objectTableWrapper.classList.remove("d-none");

  objects.forEach((item) => {
    const row = document.createElement("tr");

    const classCell = document.createElement("td");
    classCell.className = "fw-semibold";
    classCell.textContent = capitalize(item.class_name);

    const instanceCell = document.createElement("td");
    instanceCell.className = "numeric-cell text-muted";
    instanceCell.textContent = `#${item.object_index}`;

    const distanceCell = document.createElement("td");
    distanceCell.appendChild(createDistanceBadge(item.distance_label));

    const medianDepthCell = document.createElement("td");
    medianDepthCell.className = "numeric-cell text-end";
    const unitSuffix = item.distance_unit === "meters" || !item.distance_unit ? " m" : "";
    medianDepthCell.textContent = `${Number(item.median_depth).toFixed(1)}${unitSuffix}`;

    const pixelCountCell = document.createElement("td");
    pixelCountCell.className = "numeric-cell text-end";
    pixelCountCell.textContent = Number(item.pixel_count).toLocaleString("en-US");

    row.append(
      classCell,
      instanceCell,
      distanceCell,
      medianDepthCell,
      pixelCountCell,
    );
    objectDistancesBody.appendChild(row);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fileInput = document.getElementById("media-file");
  const file = fileInput.files[0];

  if (!file) {
    clearResults();
    statusBanner.className = "alert alert-warning";
    statusBanner.textContent = "Please choose an image first.";
    statusBanner.classList.remove("d-none");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  clearResults();
  submitBtn.disabled = true;
  statusBanner.className = "alert alert-info";
  statusBanner.textContent = "Processing image...";
  statusBanner.classList.remove("d-none");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed");
    }

    currentPreviewUrl = URL.createObjectURL(file);
    originalImage.src = currentPreviewUrl;
    originalImage.classList.remove("d-none");

    segmentationImage.src = data.outputs.segmentation;
    depthImage.src = data.outputs.depth;
    fusionImage.src = data.outputs.fusion;
    [segmentationImage, depthImage, fusionImage].forEach((element) => {
      element.classList.remove("d-none");
    });

    if (typeof data.latency_ms === "number" && data.latency_ms > 0) {
      latencyBadge.textContent = `${data.latency_ms.toFixed(0)} ms`;
      latencyBadge.classList.remove("d-none");
    }

    renderObjectDistances(data.object_distances);

    statusBanner.className = "alert alert-success";
    statusBanner.textContent = "Inference completed successfully.";
  } catch (error) {
    clearResults();
    statusBanner.className = "alert alert-danger";
    statusBanner.textContent = error.message;
  } finally {
    submitBtn.disabled = false;
  }
});

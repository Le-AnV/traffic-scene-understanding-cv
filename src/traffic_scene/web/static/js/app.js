const form = document.getElementById("upload-form");
const fileInput = document.getElementById("media-file");
const fileNameLabel = document.getElementById("file-name");
const submitBtn = document.getElementById("submit-btn");
const statusBanner = document.getElementById("status");
const emptyState = document.getElementById("empty-state");
const resultsSection = document.getElementById("results-section");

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

const lightbox = document.getElementById("lightbox");
const lightboxTitle = document.getElementById("lightbox-title");
const lightboxImage = document.getElementById("lightbox-image");
const lightboxClose = document.getElementById("lightbox-close");

let selectedFile = null;
let currentPreviewUrl = null;

function setStatus(message, tone = "neutral") {
  if (!message) {
    statusBanner.textContent = "";
    statusBanner.className = "status-line is-hidden";
    return;
  }

  statusBanner.textContent = message;
  statusBanner.className = "status-line";
  if (tone === "error") {
    statusBanner.classList.add("status-line--error");
  } else if (tone === "warn") {
    statusBanner.classList.add("status-line--warn");
  }
}

function setSelectedFile(file) {
  if (!file) {
    selectedFile = null;
    fileNameLabel.textContent = "Choose image";
    return;
  }
  selectedFile = file;
  fileNameLabel.textContent = file.name;
  fileNameLabel.title = file.name;
  setStatus("");
}

function clearResults() {
  if (currentPreviewUrl) {
    URL.revokeObjectURL(currentPreviewUrl);
    currentPreviewUrl = null;
  }

  [originalImage, segmentationImage, depthImage, fusionImage].forEach((img) => {
    img.removeAttribute("src");
  });

  latencyBadge.classList.add("is-hidden");
  latencyBadge.textContent = "";

  resultsSection.classList.add("is-hidden");
  emptyState.classList.remove("is-hidden");

  objectsCardRow.classList.add("is-hidden");
  objectsEmptyState.classList.add("is-hidden");
  objectTableWrapper.classList.add("is-hidden");
  objectDistancesBody.replaceChildren();
  objectCountBadge.textContent = "0 objects";
}

function capitalize(value) {
  if (!value) {
    return "";
  }
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function createProximityTag(distanceLabel) {
  const normalized = String(distanceLabel || "unknown").toLowerCase();
  const tag = document.createElement("span");
  tag.className = "proximity-tag";

  if (normalized === "near") {
    tag.classList.add("proximity-tag--near");
  } else if (normalized === "medium") {
    tag.classList.add("proximity-tag--medium");
  } else {
    tag.classList.add("proximity-tag--far");
  }

  const dot = document.createElement("span");
  dot.className = "proximity-dot";
  dot.setAttribute("aria-hidden", "true");

  const text = document.createElement("span");
  text.textContent = capitalize(normalized);

  tag.append(dot, text);
  return tag;
}

function renderObjectDistances(items) {
  const objects = Array.isArray(items) ? items : [];
  objectDistancesBody.replaceChildren();

  const count = objects.length;
  objectCountBadge.textContent = `${count} ${count === 1 ? "object" : "objects"}`;
  objectsCardRow.classList.remove("is-hidden");

  if (count === 0) {
    objectsEmptyState.classList.remove("is-hidden");
    objectTableWrapper.classList.add("is-hidden");
    return;
  }

  objectsEmptyState.classList.add("is-hidden");
  objectTableWrapper.classList.remove("is-hidden");

  objects.forEach((item) => {
    const row = document.createElement("tr");

    const classCell = document.createElement("td");
    classCell.className = "class-cell";
    classCell.textContent = capitalize(item.class_name);

    const instanceCell = document.createElement("td");
    instanceCell.className = "muted-cell";
    instanceCell.textContent = `#${item.object_index}`;

    const proximityCell = document.createElement("td");
    proximityCell.appendChild(createProximityTag(item.distance_label));

    const medianDepthCell = document.createElement("td");
    medianDepthCell.className = "num-col";
    const unitSuffix = item.distance_unit === "meters" || !item.distance_unit ? " m" : "";
    medianDepthCell.textContent = `${Number(item.median_depth).toFixed(1)}${unitSuffix}`;

    const pixelCountCell = document.createElement("td");
    pixelCountCell.className = "num-col";
    pixelCountCell.textContent = Number(item.pixel_count).toLocaleString("en-US");

    row.append(
      classCell,
      instanceCell,
      proximityCell,
      medianDepthCell,
      pixelCountCell,
    );
    objectDistancesBody.appendChild(row);
  });
}

function openLightbox(imgElement) {
  if (!imgElement || !imgElement.src || !lightbox) {
    return;
  }
  const title = imgElement.dataset.zoomTitle || imgElement.alt || "Preview";
  lightboxTitle.textContent = title;
  lightboxImage.src = imgElement.src;
  lightboxImage.alt = title;
  if (typeof lightbox.showModal === "function") {
    lightbox.showModal();
  }
}

function closeLightbox() {
  if (!lightbox) {
    return;
  }
  if (lightbox.open && typeof lightbox.close === "function") {
    lightbox.close();
  }
  lightboxImage.removeAttribute("src");
}

// File picker selection
fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  setSelectedFile(file || null);
});

// Prevent browser from navigating away on accidental drop outside dropzone
["dragover", "drop"].forEach((eventName) => {
  document.addEventListener(eventName, (event) => {
    event.preventDefault();
  });
});

// Dropzone click, keyboard, and drag-and-drop interactions
emptyState.addEventListener("click", () => {
  fileInput.click();
});

emptyState.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

["dragenter", "dragover"].forEach((eventName) => {
  emptyState.addEventListener(eventName, (event) => {
    event.preventDefault();
    emptyState.classList.add("is-dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  emptyState.addEventListener(eventName, (event) => {
    event.preventDefault();
    emptyState.classList.remove("is-dragover");
  });
});

emptyState.addEventListener("drop", (event) => {
  const files = event.dataTransfer && event.dataTransfer.files;
  if (!files || files.length === 0) {
    return;
  }
  const file = files[0];
  if (!file.type.startsWith("image/")) {
    setStatus("Please drop a valid image file (PNG, JPG, or WebP).", "warn");
    return;
  }
  setSelectedFile(file);
});

// Lightbox zoom handlers
document.querySelectorAll(".result-image").forEach((img) => {
  img.addEventListener("click", () => openLightbox(img));
});

lightboxClose.addEventListener("click", closeLightbox);

lightbox.addEventListener("click", (event) => {
  if (event.target === lightbox) {
    closeLightbox();
  }
});

lightbox.addEventListener("close", () => {
  lightboxImage.removeAttribute("src");
});

// Inference submission
form.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!selectedFile) {
    setStatus("Please choose an image first.", "warn");
    return;
  }

  const formData = new FormData();
  formData.append("file", selectedFile);

  clearResults();
  submitBtn.disabled = true;
  submitBtn.textContent = "Running...";
  setStatus("Running segmentation and metric depth inference...");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed");
    }

    currentPreviewUrl = URL.createObjectURL(selectedFile);
    originalImage.src = currentPreviewUrl;
    segmentationImage.src = data.outputs.segmentation;
    depthImage.src = data.outputs.depth;
    fusionImage.src = data.outputs.fusion;

    if (typeof data.latency_ms === "number" && data.latency_ms > 0) {
      latencyBadge.textContent = `${Math.round(data.latency_ms).toLocaleString("en-US")} ms`;
      latencyBadge.classList.remove("is-hidden");
    }

    renderObjectDistances(data.object_distances);
    emptyState.classList.add("is-hidden");
    resultsSection.classList.remove("is-hidden");
    setStatus("");
  } catch (error) {
    clearResults();
    setStatus(error.message || "Prediction failed.", "error");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Run Inference";
  }
});

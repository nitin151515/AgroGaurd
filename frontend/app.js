const state = {
  selectedBlob: null,
  selectedName: "leaf.jpg",
  originalObjectUrl: null,
  lastResponse: null,
  activeView: "overlay",
  stream: null,
};

const els = {
  statusPill: document.getElementById("model-status-pill"),
  tabUpload: document.getElementById("tab-upload"),
  tabCamera: document.getElementById("tab-camera"),
  uploadPanel: document.getElementById("upload-panel"),
  cameraPanel: document.getElementById("camera-panel"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  cameraVideo: document.getElementById("camera-video"),
  cameraCanvas: document.getElementById("camera-canvas"),
  startCameraBtn: document.getElementById("start-camera-btn"),
  captureBtn: document.getElementById("capture-btn"),
  stopCameraBtn: document.getElementById("stop-camera-btn"),
  cameraError: document.getElementById("camera-error"),
  confSlider: document.getElementById("conf-slider"),
  confSliderVal: document.getElementById("conf-slider-val"),
  gradcamToggle: document.getElementById("gradcam-toggle"),
  analyzeBtn: document.getElementById("analyze-btn"),
  apiError: document.getElementById("api-error"),
  emptyState: document.getElementById("empty-state"),
  resultsContent: document.getElementById("results-content"),
  statusBanner: document.getElementById("status-banner"),
  previewImg: document.getElementById("preview-img"),
  saliencyNote: document.getElementById("saliency-note"),
  top3Heading: document.getElementById("top3-heading"),
  top3List: document.getElementById("top3-list"),
  latencyBadge: document.getElementById("latency-badge"),
  mConf: document.getElementById("m-conf"),
  mEntropy: document.getElementById("m-entropy"),
  mMargin: document.getElementById("m-margin"),
  mTemp: document.getElementById("m-temp"),
};

async function loadModelInfo() {
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const info = await res.json();
    els.statusPill.textContent = `Ready | ${info.source_experiment} | T=${info.temperature} | ${info.num_classes} classes`;
    els.statusPill.className = "status-pill status-ready";
    const defaultPct = Math.round(info.default_confidence_threshold * 100);
    els.confSlider.value = String(defaultPct);
    els.confSliderVal.textContent = `${defaultPct}%`;
  } catch (err) {
    els.statusPill.textContent = "Backend unavailable";
    els.statusPill.className = "status-pill status-error";
  }
}

function setInputMode(mode) {
  const isUpload = mode === "upload";
  els.tabUpload.classList.toggle("active", isUpload);
  els.tabCamera.classList.toggle("active", !isUpload);
  els.uploadPanel.classList.toggle("hidden", !isUpload);
  els.cameraPanel.classList.toggle("hidden", isUpload);
  if (isUpload) stopCamera();
}

function setSelectedFile(blob, name) {
  if (state.originalObjectUrl) URL.revokeObjectURL(state.originalObjectUrl);
  state.selectedBlob = blob;
  state.selectedName = name;
  state.originalObjectUrl = URL.createObjectURL(blob);
  els.analyzeBtn.disabled = false;
  els.apiError.classList.add("hidden");

  // Show immediate preview in Original view before analysis
  els.emptyState.classList.add("hidden");
  els.resultsContent.classList.remove("hidden");
  els.statusBanner.className = "alert alert-ok";
  els.statusBanner.innerHTML = `<strong>Sample loaded:</strong> ${escapeHtml(name)}. Click <em>Analyze Leaf Sample</em> to run calibrated diagnostics.`;
  state.lastResponse = null;
  state.activeView = "original";
  updateVisualTabs();
  els.previewImg.src = state.originalObjectUrl;
  els.top3List.innerHTML = "";
  els.saliencyNote.textContent = "";
}

async function startCamera() {
  els.cameraError.classList.add("hidden");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.cameraError.textContent = "Camera API is unavailable in this browser context. Please use Upload File.";
    els.cameraError.classList.remove("hidden");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    els.cameraVideo.srcObject = state.stream;
    els.captureBtn.disabled = false;
    els.stopCameraBtn.disabled = false;
    els.startCameraBtn.disabled = true;
  } catch (err) {
    els.cameraError.textContent = `Could not access camera: ${err.message}`;
    els.cameraError.classList.remove("hidden");
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  els.cameraVideo.srcObject = null;
  els.captureBtn.disabled = true;
  els.stopCameraBtn.disabled = true;
  els.startCameraBtn.disabled = false;
}

function captureFromCamera() {
  const video = els.cameraVideo;
  if (!video.videoWidth) return;
  const canvas = els.cameraCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0);
  canvas.toBlob(
    (blob) => {
      if (blob) setSelectedFile(blob, "camera_capture.jpg");
    },
    "image/jpeg",
    0.92
  );
}

async function analyzeSample() {
  if (!state.selectedBlob) return;
  els.analyzeBtn.disabled = true;
  els.analyzeBtn.textContent = "Analyzing...";
  els.apiError.classList.add("hidden");

  try {
    const form = new FormData();
    form.append("file", state.selectedBlob, state.selectedName);
    const thr = Number(els.confSlider.value) / 100.0;
    const includeCam = els.gradcamToggle.checked;
    const url = `/api/predict?confidence_threshold=${thr.toFixed(2)}&include_gradcam=${includeCam}`;

    const res = await fetch(url, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Server returned ${res.status}`);
    }
    state.lastResponse = data;
    renderResponse(data);
  } catch (err) {
    els.apiError.textContent = err.message;
    els.apiError.classList.remove("hidden");
  } finally {
    els.analyzeBtn.disabled = false;
    els.analyzeBtn.textContent = "Analyze Leaf Sample";
  }
}

function renderResponse(data) {
  els.emptyState.classList.add("hidden");
  els.resultsContent.classList.remove("hidden");

  const u = data.uncertainty;
  if (u.abstained) {
    els.statusBanner.className = "alert alert-warn";
    els.statusBanner.innerHTML =
      `<strong>Uncertain Prediction — Model Abstained</strong><br>` +
      `Reason: ${escapeHtml(u.reason || "Insufficient confidence")}.<br>` +
      `${escapeHtml(u.guidance)}`;
    els.top3Heading.textContent = "Unverified Top-3 Candidate Hypotheses (Abstained)";
  } else {
    const p = data.prediction;
    els.statusBanner.className = "alert alert-ok";
    els.statusBanner.innerHTML =
      `<strong>Diagnosis: ${escapeHtml(p.crop)} &mdash; ${escapeHtml(p.condition)}</strong> ` +
      `(${p.confidence_pct.toFixed(1)}% calibrated confidence)<br>` +
      `${escapeHtml(u.guidance)}`;
    els.top3Heading.textContent = "Top-3 Calibrated Predictions";
  }

  state.activeView = data.gradcam.enabled && data.gradcam.overlay_data_url ? "overlay" : "original";
  updateVisualTabs();
  updatePreviewImage();

  if (data.gradcam.enabled && data.gradcam.center_to_border_ratio !== null) {
    els.saliencyNote.textContent =
      `Grad-CAM center-to-border attribution ratio: ${data.gradcam.center_to_border_ratio.toFixed(2)}x ` +
      `(>1.0 indicates stronger focus on central leaf region than edges).`;
  } else {
    els.saliencyNote.textContent = "Grad-CAM visualization disabled for this request.";
  }

  els.top3List.innerHTML = data.top_3
    .map(
      (item) => `
      <div class="pred-row ${u.abstained ? "uncertain-row" : ""}">
        <div class="pred-row-head">
          <span><strong>#${item.rank}</strong> ${escapeHtml(item.label)}</span>
          <strong>${item.confidence_pct.toFixed(1)}%</strong>
        </div>
        <div class="pred-bar-track">
          <div class="pred-bar-fill" style="width: ${Math.min(100, item.confidence_pct)}%"></div>
        </div>
      </div>`
    )
    .join("");

  els.mConf.textContent = `${(u.calibrated_confidence * 100).toFixed(1)}%`;
  els.mEntropy.textContent = u.normalized_entropy.toFixed(3);
  els.mMargin.textContent = `${(u.top2_margin * 100).toFixed(1)}%`;
  els.mTemp.textContent = u.temperature.toFixed(2);

  els.latencyBadge.classList.remove("hidden");
  els.latencyBadge.textContent = `Inference: ${data.latency_ms.inference_ms} ms | Total: ${data.latency_ms.total_ms} ms`;
}

function updateVisualTabs() {
  document.querySelectorAll(".vis-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === state.activeView);
  });
}

function updatePreviewImage() {
  if (!state.lastResponse) {
    els.previewImg.src = state.originalObjectUrl || "";
    return;
  }
  const cam = state.lastResponse.gradcam;
  if (state.activeView === "overlay" && cam.overlay_data_url) {
    els.previewImg.src = cam.overlay_data_url;
  } else if (state.activeView === "heatmap" && cam.heatmap_data_url) {
    els.previewImg.src = cam.heatmap_data_url;
  } else {
    els.previewImg.src = state.originalObjectUrl || "";
  }
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Event bindings
els.tabUpload.addEventListener("click", () => setInputMode("upload"));
els.tabCamera.addEventListener("click", () => setInputMode("camera"));

els.fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    setSelectedFile(e.target.files[0], e.target.files[0].name);
  }
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("dragover");
});

els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("dragover");
});

els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    setSelectedFile(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
  }
});

els.startCameraBtn.addEventListener("click", startCamera);
els.stopCameraBtn.addEventListener("click", stopCamera);
els.captureBtn.addEventListener("click", captureFromCamera);

els.confSlider.addEventListener("input", (e) => {
  els.confSliderVal.textContent = `${e.target.value}%`;
});

els.analyzeBtn.addEventListener("click", analyzeSample);

document.querySelectorAll(".vis-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeView = btn.dataset.view;
    updateVisualTabs();
    updatePreviewImage();
  });
});

loadModelInfo();

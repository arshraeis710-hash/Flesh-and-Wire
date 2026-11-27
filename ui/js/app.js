/* Flesh and Wire — presentation layer only.
   API contract expected from the FastAPI service:
   GET  /api/health
   POST /api/predict?model=both|vit|efficientnet  (multipart field: file)

   Keep inference and model loading in Python. This file only manages UI state,
   image selection, request/response presentation, and navigation.
*/

(() => {
  "use strict";

  const API_BASE = "http://127.0.0.1:8000";
  const MAX_FILE_BYTES = 20 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

  const elements = {
    engineLed: document.getElementById("engine-led"),
    engineStatus: document.getElementById("engine-status"),
    backendHint: document.getElementById("backend-hint"),
    deviceValue: document.getElementById("device-value"),
    dropzone: document.getElementById("dropzone"),
    imageInput: document.getElementById("image-input"),
    dropzoneEmpty: document.getElementById("dropzone-empty"),
    dropzonePreview: document.getElementById("dropzone-preview"),
    imagePreview: document.getElementById("image-preview"),
    fileName: document.getElementById("file-name"),
    fileDetails: document.getElementById("file-details"),
    fileCounter: document.getElementById("file-counter"),
    chooseButton: document.getElementById("choose-button"),
    removeImage: document.getElementById("remove-image"),
    replaceImage: document.getElementById("replace-image"),
    analyzeButton: document.getElementById("analyze-button"),
    clearButton: document.getElementById("clear-button"),
    modelOptions: [...document.querySelectorAll(".model-option")],
    resultsSection: document.getElementById("results-section"),
    resultSummary: document.getElementById("result-summary"),
    summaryMark: document.getElementById("summary-mark"),
    summaryTitle: document.getElementById("summary-title"),
    summaryDescription: document.getElementById("summary-description"),
    agreementSeal: document.getElementById("agreement-seal"),
    resultGrid: document.getElementById("result-grid"),
    scanOverlay: document.getElementById("scan-overlay"),
    scanMessage: document.getElementById("scan-message"),
    toast: document.getElementById("toast"),
    navLinks: [...document.querySelectorAll(".nav-link")],
  };

  const state = {
    file: null,
    previewUrl: null,
    selectedModel: "both",
    busy: false,
    engineOnline: false,
    toastTimer: null,
  };

  function showToast(message) {
    elements.toast.textContent = message;
    elements.toast.classList.add("is-visible");
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => {
      elements.toast.classList.remove("is-visible");
    }, 4200);
  }

  function setEngineStatus(status, detail = "") {
    const isOnline = status === "online";
    state.engineOnline = isOnline;
    elements.engineLed.classList.toggle("is-online", isOnline);
    elements.engineLed.classList.toggle("is-offline", !isOnline);
    elements.engineStatus.textContent = isOnline ? "ENGINE CONNECTED" : "ENGINE OFFLINE";
    elements.backendHint.classList.toggle("is-online", isOnline);
    elements.backendHint.classList.toggle("is-offline", !isOnline);
    elements.backendHint.innerHTML = `<span class="hint-dot"></span>${isOnline ? "LOCAL ANALYSIS SERVICE CONNECTED" : "LOCAL ANALYSIS SERVICE UNAVAILABLE"}`;
    if (detail) elements.deviceValue.textContent = detail.toUpperCase();
    else if (!isOnline) elements.deviceValue.textContent = "NOT CONNECTED";
  }

  async function checkBackend() {
    try {
      const response = await fetch(`${API_BASE}/api/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: AbortSignal.timeout(2500),
      });
      if (!response.ok) throw new Error(`Health check returned ${response.status}`);
      const data = await response.json();
      const device = typeof data.device === "string" ? data.device : "READY";
      setEngineStatus("online", device);
      return data;
    } catch (_error) {
      setEngineStatus("offline");
      return null;
    }
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function validateFile(file) {
    if (!file) return "No file was selected.";
    if (!ALLOWED_TYPES.has(file.type)) return "Unsupported image. Please select a JPG, PNG, or WEBP file.";
    if (file.size > MAX_FILE_BYTES) return "This image exceeds the 20 MB file limit.";
    if (file.size === 0) return "The selected file is empty.";
    return null;
  }

  function chooseFile(file) {
    const error = validateFile(file);
    if (error) {
      showToast(error);
      return;
    }

    clearResults();
    state.file = file;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);
    elements.imagePreview.src = state.previewUrl;
    elements.fileName.textContent = file.name;
    elements.fileDetails.textContent = `${formatBytes(file.size)} · ${file.type.split("/")[1].toUpperCase()}`;
    elements.fileCounter.textContent = "01 FILE ATTACHED";
    elements.dropzoneEmpty.hidden = true;
    elements.dropzonePreview.hidden = false;
    elements.analyzeButton.disabled = false;
    showToast("Evidence attached to case FW–001.");
  }

  function clearResults() {
    elements.resultsSection.hidden = true;
    elements.resultGrid.replaceChildren();
  }

  function clearCase() {
    if (state.busy) return;
    state.file = null;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
    elements.imagePreview.removeAttribute("src");
    elements.imageInput.value = "";
    elements.dropzoneEmpty.hidden = false;
    elements.dropzonePreview.hidden = true;
    elements.fileCounter.textContent = "NO FILE SELECTED";
    elements.analyzeButton.disabled = true;
    clearResults();
    showToast("Case cleared. The examination desk is ready.");
  }

  function setSelectedModel(model) {
    state.selectedModel = model;
    elements.modelOptions.forEach((button) => {
      const selected = button.dataset.model === model;
      button.classList.toggle("is-selected", selected);
      button.setAttribute("aria-checked", String(selected));
    });
    clearResults();
  }

  function setBusy(busy) {
    state.busy = busy;
    elements.analyzeButton.disabled = busy || !state.file;
    elements.clearButton.disabled = busy;
    elements.modelOptions.forEach((button) => { button.disabled = busy; });
    elements.scanOverlay.hidden = !busy;
    elements.scanMessage.textContent = busy ? "Submitting evidence to the local analysis service…" : "";
  }

  function numberOrNull(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function percent(value) {
    const number = numberOrNull(value);
    if (number === null) return "—";
    const normalized = number <= 1 ? number * 100 : number;
    return `${Math.max(0, Math.min(100, normalized)).toFixed(2)}%`;
  }

  function escapeText(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[character]);
  }

  function normalizeResponse(data, selectedModel) {
    if (data && data.models && typeof data.models === "object") {
      return {
        models: data.models,
        agreement: data.agreement || null,
        timing: data.timing_ms || data.timing || {},
        image: data.image || {},
      };
    }
    if (data && typeof data.prediction === "string") {
      return {
        models: { [selectedModel]: data },
        agreement: null,
        timing: data.timing_ms || {},
        image: data.image || {},
      };
    }
    throw new Error("The analysis service returned an unrecognised response format.");
  }

  function buildResultCard(modelName, result) {
    const isVit = modelName === "vit";
    const title = isVit ? "VISION TRANSFORMER / 01" : "EFFICIENTNET / 02";
    const prediction = escapeText(result.prediction || "Unknown");
    const confidence = percent(result.confidence ?? result.confidence_percent);
    const probabilities = result.probabilities || {};
    const original = numberOrNull(probabilities.Original);
    const ai = numberOrNull(probabilities["AI-generated"]);
    const originalPercent = original === null ? 0 : original <= 1 ? original * 100 : original;
    const aiPercent = ai === null ? 0 : ai <= 1 ? ai * 100 : ai;
    const timing = result.timing_ms || {};
    const inference = numberOrNull(timing.inference);
    const inferenceText = inference === null ? "—" : `${inference.toFixed(2)} ms`;

    const card = document.createElement("article");
    card.className = "result-card";
    card.innerHTML = `
      <div class="result-card-head"><span class="result-card-name">${title}</span><span class="result-card-tag">INDEPENDENT FINDING</span></div>
      <div class="result-verdict">${prediction}</div>
      <div class="result-confidence">CONFIDENCE SCORE / ${confidence}</div>
      <div class="probability-row">
        <div class="probability-item"><span>ORIGINAL</span><div class="probability-track"><div class="probability-fill" style="width:${Math.max(0, Math.min(100, originalPercent))}%"></div></div><span class="probability-value">${percent(original)}</span></div>
        <div class="probability-item"><span>AI-GENERATED</span><div class="probability-track"><div class="probability-fill ai-fill" style="width:${Math.max(0, Math.min(100, aiPercent))}%"></div></div><span class="probability-value">${percent(ai)}</span></div>
      </div>
      <div class="result-meta"><span>DEVICE / ${escapeText(result.device || "CONNECTED")}</span><span>INFERENCE / ${inferenceText}</span></div>
    `;
    return card;
  }

  function renderResults(normalized) {
    elements.resultGrid.replaceChildren();
    const entries = Object.entries(normalized.models);
    entries.forEach(([modelName, result]) => {
      if (result && typeof result === "object") {
        elements.resultGrid.appendChild(buildResultCard(modelName, result));
      }
    });

    const agreement = normalized.agreement;
    const isDual = entries.length > 1;
    const agree = agreement ? agreement.models_agree === true : null;
    elements.resultSummary.classList.toggle("is-disagreement", isDual && agree === false);

    if (!isDual) {
      const single = entries[0]?.[1] || {};
      elements.summaryMark.textContent = "01";
      elements.summaryTitle.textContent = single.prediction || "Analysis complete";
      elements.summaryDescription.textContent = "Single-model examination completed. This finding represents one classifier's output.";
      elements.agreementSeal.innerHTML = "SINGLE<br>MODEL";
    } else if (agree) {
      elements.summaryMark.textContent = "=";
      elements.summaryTitle.textContent = `Both systems indicate ${agreement.prediction || entries[0][1].prediction}.`;
      elements.summaryDescription.textContent = "The two independent classifiers returned the same class. Agreement is not proof of image origin.";
      elements.agreementSeal.innerHTML = "SYSTEMS<br>AGREE";
    } else {
      elements.summaryMark.textContent = "≠";
      elements.summaryTitle.textContent = "The systems disagree.";
      elements.summaryDescription.textContent = "The models returned different classes. Treat this image as inconclusive and review the independent findings.";
      elements.agreementSeal.innerHTML = "REVIEW<br>REQUIRED";
    }

    elements.resultsSection.hidden = false;
    elements.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function analyzeEvidence() {
    if (!state.file || state.busy) return;
    if (!state.engineOnline) {
      await checkBackend();
      if (!state.engineOnline) {
        showToast("Analysis service is offline. Start the FastAPI backend, then retry.");
        return;
      }
    }

    setBusy(true);
    try {
      const formData = new FormData();
      formData.append("file", state.file, state.file.name);
      const url = new URL(`${API_BASE}/api/predict`);
      url.searchParams.set("model", state.selectedModel);

      const response = await fetch(url, {
        method: "POST",
        body: formData,
        headers: { Accept: "application/json" },
      });

      let data;
      try { data = await response.json(); }
      catch (_error) { throw new Error(`Analysis service returned HTTP ${response.status} without JSON.`); }
      if (!response.ok) {
        const detail = data?.detail || data?.message || `Analysis request failed (${response.status}).`;
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }

      const normalized = normalizeResponse(data, state.selectedModel);
      renderResults(normalized);
      showToast("Examination complete. Findings added to the case record.");
      setEngineStatus("online", data.device || normalized.models.vit?.device || normalized.models.efficientnet?.device || "READY");
    } catch (error) {
      const message = error instanceof Error ? error.message : "An unexpected analysis error occurred.";
      showToast(message);
      console.error("Flesh and Wire analysis error:", error);
    } finally {
      setBusy(false);
    }
  }

  function bindEvents() {
    elements.chooseButton.addEventListener("click", (event) => {
      event.stopPropagation();
      elements.imageInput.click();
    });
    elements.replaceImage.addEventListener("click", () => elements.imageInput.click());
    elements.dropzone.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      if (!state.file) elements.imageInput.click();
    });
    elements.dropzone.addEventListener("keydown", (event) => {
      if ((event.key === "Enter" || event.key === " ") && !state.file) {
        event.preventDefault();
        elements.imageInput.click();
      }
    });
    elements.imageInput.addEventListener("change", (event) => {
      const file = event.target.files?.[0];
      if (file) chooseFile(file);
    });
    elements.removeImage.addEventListener("click", clearCase);
    elements.clearButton.addEventListener("click", clearCase);
    elements.analyzeButton.addEventListener("click", analyzeEvidence);
    elements.modelOptions.forEach((button) => {
      button.addEventListener("click", () => setSelectedModel(button.dataset.model));
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      elements.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        elements.dropzone.classList.add("is-dragging");
      });
    });
    ["dragleave", "drop"].forEach((eventName) => {
      elements.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        elements.dropzone.classList.remove("is-dragging");
      });
    });
    elements.dropzone.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (file) chooseFile(file);
    });

    elements.navLinks.forEach((link) => {
      link.addEventListener("click", () => {
        elements.navLinks.forEach((item) => item.classList.toggle("is-active", item === link));
      });
    });
  }

  bindEvents();
  checkBackend();
  window.setInterval(checkBackend, 15000);
})();

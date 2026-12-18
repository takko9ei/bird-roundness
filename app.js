/**
 * Bird roundness detection – frontend logic.
 * Handles file selection, drag-and-drop, upload via Fetch, and result rendering.
 */

// -----------------------------------------------------------------------------
// DOM references
// -----------------------------------------------------------------------------
const uploadZone = document.getElementById("uploadZone");
const fileInput = document.getElementById("fileInput");
const filesCountEl = document.getElementById("filesCount");
const btnDetect = document.getElementById("btnDetect");
const loadingEl = document.getElementById("loading");
const resultsSection = document.getElementById("resultsSection");
const resultsGrid = document.getElementById("resultsGrid");

// Selected files to send on "开始检测"
let selectedFiles = [];

// -----------------------------------------------------------------------------
// Upload zone: click opens file picker
// -----------------------------------------------------------------------------
uploadZone.addEventListener("click", function (e) {
  if (e.target === fileInput) return;
  fileInput.click();
});

// -----------------------------------------------------------------------------
// File input change: user chose files from dialog
// -----------------------------------------------------------------------------
fileInput.addEventListener("change", function () {
  const files = Array.from(this.files || []);
  setSelectedFiles(files);
});

// -----------------------------------------------------------------------------
// Drag and drop
// -----------------------------------------------------------------------------
uploadZone.addEventListener("dragover", function (e) {
  e.preventDefault();
  e.stopPropagation();
  uploadZone.classList.add("dragover");
});

uploadZone.addEventListener("dragleave", function (e) {
  e.preventDefault();
  e.stopPropagation();
  uploadZone.classList.remove("dragover");
});

uploadZone.addEventListener("drop", function (e) {
  e.preventDefault();
  e.stopPropagation();
  uploadZone.classList.remove("dragover");
  const files = Array.from(e.dataTransfer.files || []).filter(function (f) {
    return f.type.startsWith("image/");
  });
  setSelectedFiles(files);
  fileInput.files = e.dataTransfer.files;
});

// -----------------------------------------------------------------------------
// Update UI when selected files change
// -----------------------------------------------------------------------------
function setSelectedFiles(files) {
  selectedFiles = files;
  if (files.length === 0) {
    filesCountEl.textContent = "";
    btnDetect.disabled = true;
  } else {
    filesCountEl.textContent = "已选择 " + files.length + " 张图片";
    btnDetect.disabled = false;
  }
}

// -----------------------------------------------------------------------------
// "开始检测": POST files to backend, then show results
// -----------------------------------------------------------------------------
btnDetect.addEventListener("click", async function () {
  if (selectedFiles.length === 0) return;

  const formData = new FormData();
  selectedFiles.forEach(function (file) {
    formData.append("files", file);
  });

  showLoading(true);
  hideResults();

  try {
    const response = await fetch("http://127.0.0.1:8000/api/upload", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      let detail = "";
      try {
        detail = (await response.json()).detail || "";
      } catch (e) {
        // Non-JSON error body; fall through to the status-only message.
      }
      throw new Error("请求失败: " + response.status + (detail ? "\n" + detail : ""));
    }

    const data = await response.json();
    showResults(data);
  } catch (err) {
    console.error(err);
    alert("请求失败，请确认后端服务已启动（http://127.0.0.1:8000）。\n" + err.message);
  } finally {
    showLoading(false);
  }
});

// -----------------------------------------------------------------------------
// Loading overlay visibility
// -----------------------------------------------------------------------------
function showLoading(show) {
  if (show) {
    loadingEl.classList.add("visible");
  } else {
    loadingEl.classList.remove("visible");
  }
}

// -----------------------------------------------------------------------------
// Hide results and clear grid
// -----------------------------------------------------------------------------
function hideResults() {
  resultsSection.classList.remove("visible");
  resultsGrid.innerHTML = "";
}

// -----------------------------------------------------------------------------
// Render result cards from API response: array of { filename, image_base64, roundness }
// -----------------------------------------------------------------------------
function showResults(items) {
  resultsGrid.innerHTML = "";
  if (!items || items.length === 0) {
    resultsSection.classList.add("visible");
    resultsGrid.innerHTML = "<p style='color:var(--text-muted)'>暂无结果</p>";
    return;
  }

  items.forEach(function (item) {
    const card = document.createElement("div");
    card.className = "result-card";

    const imgWrap = document.createElement("div");
    imgWrap.className = "img-wrap";
    const img = document.createElement("img");
    img.alt = item.filename || "检测结果";
    if (item.image_base64) {
      img.src = "data:image/png;base64," + item.image_base64;
    } else {
      img.src = "";
      imgWrap.textContent = "无图像";
    }
    imgWrap.appendChild(img);
    card.appendChild(imgWrap);

    const info = document.createElement("div");
    info.className = "info";

    const filenameEl = document.createElement("p");
    filenameEl.className = "filename";
    filenameEl.textContent = item.filename || "未命名";
    info.appendChild(filenameEl);

    const labelEl = document.createElement("p");
    labelEl.className = "roundness-label";
    labelEl.textContent = "圆度";
    info.appendChild(labelEl);

    const valueEl = document.createElement("p");
    valueEl.className = "roundness-value";

    if (item.roundness != null) {
      const percent = (item.roundness * 100).toFixed(2);
      valueEl.textContent = percent + "%";
      if (item.roundness >= 0.8) {
        valueEl.classList.add("high");
      } else if (item.roundness >= 0.5) {
        valueEl.classList.add("mid");
      } else {
        valueEl.classList.add("low");
      }
    } else {
      valueEl.textContent = item.error || "无法可靠测量";
      valueEl.classList.add("none");
    }
    info.appendChild(valueEl);
    if (item.ams_roundness != null && item.method_difference != null && item.uncertainty != null) {
      const details = document.createElement("p");
      details.className = "roundness-label";
      details.textContent = `AMS ${(item.ams_roundness * 100).toFixed(2)}% · ` +
        `两法差 ${(item.method_difference * 100).toFixed(2)} 个百分点 · ` +
        `三次极差 ${(item.uncertainty * 100).toFixed(2)} 个百分点`;
      info.appendChild(details);
    }
    if (item.ambiguous) {
      const warning = document.createElement("p");
      warning.className = "roundness-label";
      warning.textContent = "多只鸟的候选得分接近，主鸟选择存在歧义。";
      info.appendChild(warning);
    }
    if (item.warnings?.includes("low_raw_solidity")) {
      const warning = document.createElement("p");
      warning.className = "roundness-label";
      warning.textContent = "原始掩膜紧实度偏低，常见于长喙或展开的尾羽。";
      info.appendChild(warning);
    }
    card.appendChild(info);

    resultsGrid.appendChild(card);
  });

  resultsSection.classList.add("visible");
}

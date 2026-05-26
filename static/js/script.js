const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const predictBtn = document.getElementById("predictBtn");
const loader = document.getElementById("loader");
const errorText = document.getElementById("errorText");
const predClass = document.getElementById("predClass");
const predConfidence = document.getElementById("predConfidence");
const downloadReportBtn = document.getElementById("downloadReportBtn");
const themeToggle = document.getElementById("themeToggle");

let uploadedFilePath = "";
let latestPrediction = null;

// Restore theme setting.
if (localStorage.getItem("theme") === "dark") {
  document.body.classList.add("dark");
}

themeToggle.addEventListener("click", () => {
  document.body.classList.toggle("dark");
  localStorage.setItem("theme", document.body.classList.contains("dark") ? "dark" : "light");
});

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragover");
  const file = event.dataTransfer.files[0];
  if (file) handleFileSelection(file);
});
fileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) handleFileSelection(file);
});

function setLoading(isLoading) {
  loader.classList.toggle("hidden", !isLoading);
  predictBtn.disabled = isLoading || !uploadedFilePath;
}

function showError(message) {
  errorText.textContent = message || "";
}

function resetResult() {
  predClass.textContent = "-";
  predConfidence.textContent = "-";
  latestPrediction = null;
  downloadReportBtn.disabled = true;
}

async function handleFileSelection(file) {
  resetResult();
  showError("");

  const validTypes = ["image/png", "image/jpeg", "image/jpg", "image/webp"];
  if (!validTypes.includes(file.type)) {
    showError("Please upload a valid image file (png/jpg/jpeg/webp).");
    return;
  }

  preview.src = URL.createObjectURL(file);
  preview.classList.remove("hidden");

  const formData = new FormData();
  formData.append("file", file);

  try {
    setLoading(true);
    const response = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await response.json();
    if (!data.success) throw new Error(data.message || "Upload failed.");
    uploadedFilePath = data.file_path;
    predictBtn.disabled = false;
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false);
  }
}

predictBtn.addEventListener("click", async () => {
  if (!uploadedFilePath) return;

  try {
    showError("");
    setLoading(true);
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_path: uploadedFilePath }),
    });

    const data = await response.json();
    if (!data.success) throw new Error(data.message || "Prediction failed.");

    latestPrediction = data.prediction;
    predClass.textContent = latestPrediction.class_name;
    predConfidence.textContent = `${latestPrediction.confidence}%`;
    downloadReportBtn.disabled = false;
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false);
  }
});

downloadReportBtn.addEventListener("click", () => {
  if (!latestPrediction) return;

  const report = {
    timestamp: new Date().toISOString(),
    predicted_class: latestPrediction.class_name,
    confidence_percent: latestPrediction.confidence,
    class_probabilities: latestPrediction.probabilities,
  };

  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "waste_prediction_report.json";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
});

const $ = (id) => document.getElementById(id);

// name: [label, min, max, step, default]
const SLIDERS = {
  red:     ["Red compensation", 0, 2, 0.1, 1.0],
  dehaze:  ["Dehaze strength", 0, 0.95, 0.05, 0.4],
  clahe:   ["Contrast limit", 0, 5, 0.1, 1.0],
  gamma:   ["Gamma (higher is brighter)", 0.5, 2, 0.05, 1.0],
  sharpen: ["Sharpening", 0, 2, 0.1, 0.2],
};

for (const [name, [label, min, max, step, value]] of Object.entries(SLIDERS)) {
  $("sliders").insertAdjacentHTML("beforeend",
    `<label class="field">${label}: <b id="${name}Value">${value}</b>
     <input type="range" id="${name}" name="${name}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`);
  $(name).addEventListener("input", (e) => ($(name + "Value").textContent = e.target.value));
}

// Values override the slider defaults
const PRESETS = {
  natural: {},
  vivid:   { clahe: 1.8, sharpen: 0.5 },
  haze:    { dehaze: 0.65, clahe: 1.4 },
};

function markPreset(active) {
  document.querySelectorAll("[data-preset]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.preset === active)));
}

function applyPreset(preset) {
  for (const [name, s] of Object.entries(SLIDERS)) {
    $(name).value = PRESETS[preset][name] ?? s[4];
    $(name + "Value").textContent = $(name).value;
  }
  markPreset(preset);
}

document.querySelectorAll("[data-preset]").forEach((b) =>
  b.addEventListener("click", () => applyPreset(b.dataset.preset)));
$("sliders").addEventListener("input", () => markPreset(null));
$("reset").addEventListener("click", () => applyPreset("natural"));

$("demo").addEventListener("click", async () => {
  try {
    for (const [id, url] of [["image", $("form").dataset.sample], ["reference", $("form").dataset.reference]]) {
      const response = await fetch(url);
      if (!response.ok) throw new Error("Could not load the demo images.");
      const files = new DataTransfer();
      files.items.add(new File([await response.blob()], url.split("/").pop(), { type: "image/png" }));
      $(id).files = files.files;
    }
    showName();
    setStatus("Demo images loaded. Press Enhance image.");
  } catch (err) {
    setStatus(err.message, true);
  }
});

const showName = () => {
  $("fileName").textContent = $("image").files[0]?.name || "Click or drop an underwater image";
};
$("image").addEventListener("change", showName);
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop" && e.dataTransfer.files.length) {
      $("image").files = e.dataTransfer.files;
      showName();
    }
  });
}

$("split").addEventListener("input", (e) => {
  $("before").style.clipPath = `inset(0 ${100 - e.target.value}% 0 0)`;
  $("line").style.left = e.target.value + "%";
});

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").className = isError ? "error" : "";
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!$("image").files.length) return setStatus("Please choose an image first.", true);
  $("run").disabled = true;
  setStatus("Processing...");
  try {
    const response = await fetch("/api/enhance", { method: "POST", body: new FormData($("form")) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed");
    render(data);
    setStatus(`Done in ${data.time_ms} ms`);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    $("run").disabled = false;
  }
});

function render(data) {
  $("empty").hidden = true;
  $("results").hidden = false;
  $("before").src = data.original;
  $("after").src = data.enhanced;
  $("download").href = data.enhanced;

  const names = { uciqe: "UCIQE", entropy: "Entropy", psnr: "PSNR (dB)", ssim: "SSIM" };
  const { before, after } = data.metrics;
  $("metrics").innerHTML = Object.keys(after).map((k) => {
    const diff = after[k] - before[k];
    return `<tr><td>${names[k]}</td><td>${before[k].toFixed(3)}</td>
      <td>${after[k].toFixed(3)}</td><td>${diff >= 0 ? "+" : ""}${diff.toFixed(3)}</td></tr>`;
  }).join("");

  drawHistogram($("histBefore"), data.histograms.before);
  drawHistogram($("histAfter"), data.histograms.after);

  $("stages").innerHTML = data.stages.map((s, i) =>
    `<figure><img src="${s.image}" alt="${s.name}"><figcaption>${i + 1}. ${s.name}</figcaption></figure>`).join("");
}

function drawHistogram(canvas, hist) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  const peak = Math.max(...hist.r, ...hist.g, ...hist.b);
  for (const [key, colour] of [["r", "#ff6b6b"], ["g", "#51e08a"], ["b", "#5aa9ff"]]) {
    ctx.beginPath();
    hist[key].forEach((v, i) => {
      const x = (i / (hist[key].length - 1)) * width;
      const y = height - (v / peak) * (height - 8);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.strokeStyle = colour;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

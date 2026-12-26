const $ = (id) => document.getElementById(id);

const EMOJI = {
  airplane: "✈️", automobile: "🚗", bird: "🐦", cat: "🐱", deer: "🦌",
  dog: "🐶", frog: "🐸", horse: "🐴", ship: "🚢", truck: "🚚",
};

const fileInput = $("fileInput");
const dropzone = $("dropzone");
const preview = $("preview");
const predictBtn = $("predictBtn");
const errorEl = $("error");

let currentFile = null;
let currentUrl = null;
let history = [];

// emojis on the "10 things it knows" list
document.querySelectorAll(".classes li").forEach((li) => {
  li.querySelector(".cls-emoji").textContent = EMOJI[li.dataset.class];
});

// ---------- choosing an image ----------
function setImage(file) {
  if (!file || !file.type.startsWith("image/")) {
    errorEl.textContent = "That doesn't look like an image file.";
    return;
  }
  errorEl.textContent = "";
  currentFile = file;
  currentUrl = URL.createObjectURL(file);

  preview.src = currentUrl;
  preview.hidden = false;
  $("dropEmpty").hidden = true;
  predictBtn.disabled = false;
  drawTiny(currentUrl);
}

// Show the 32x32 version: centre square crop, then shrink — same as the backend
function drawTiny(url) {
  const img = new Image();
  img.onload = () => {
    const side = Math.min(img.width, img.height);
    const sx = (img.width - side) / 2;
    const sy = (img.height - side) / 2;
    const ctx = $("tiny").getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, 32, 32);
    ctx.drawImage(img, sx, sy, side, side, 0, 0, 32, 32);
    $("seesBox").hidden = false;
  };
  img.src = url;
}

fileInput.addEventListener("change", () => { if (fileInput.files[0]) { setImage(fileInput.files[0]); classify(); } });

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragging"); })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragging"); })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) { setImage(file); classify(); }
});
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});

// paste an image with Ctrl+V
document.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) { setImage(item.getAsFile()); classify(); }
});

// sample gallery
document.querySelectorAll(".sample").forEach((btn) =>
  btn.addEventListener("click", async () => {
    const blob = await (await fetch(btn.dataset.src)).blob();
    setImage(new File([blob], btn.title + ".png", { type: "image/png" }));
    classify();
  })
);

// ---------- classify ----------
function setLoading(on) {
  predictBtn.disabled = on;
  predictBtn.classList.toggle("loading", on);
  predictBtn.querySelector(".btn-label").textContent = on ? "Thinking..." : "Classify image";
}

async function classify() {
  if (!currentFile) return;
  errorEl.textContent = "";
  setLoading(true);
  const form = new FormData();
  form.append("image", currentFile);
  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    showResult(data);
    history.unshift({ url: currentUrl, file: currentFile, data });
    history = history.slice(0, 12);
    renderHistory();
  } catch (err) {
    errorEl.textContent = err.message === "Failed to fetch"
      ? "Can't reach the server. Is app.py running?"
      : err.message;
  } finally {
    setLoading(false);
  }
}

function showResult(data) {
  $("emptyState").hidden = true;
  const result = $("result");
  result.hidden = false;
  result.style.animation = "none"; void result.offsetWidth; result.style.animation = "";

  $("topEmoji").textContent = EMOJI[data.prediction];
  $("topLabel").textContent = data.prediction;
  $("topConf").textContent = `${data.confidence}%`;
  $("lowConf").hidden = !data.low_confidence;

  const bars = $("bars");
  bars.innerHTML = "";
  data.probabilities.forEach(({ label, prob }) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${EMOJI[label]}</span><span class="name">${label}</span>
      <span class="track"><span class="fill"></span></span><span class="pct">${prob}%</span>`;
    bars.appendChild(li);
    requestAnimationFrame(() => { li.querySelector(".fill").style.width = `${Math.max(prob, 0.5)}%`; });
  });

  document.querySelectorAll(".classes li").forEach((li) =>
    li.classList.toggle("active", li.dataset.class === data.prediction)
  );
}

function renderHistory() {
  const ul = $("history");
  ul.innerHTML = "";
  if (!history.length) {
    ul.innerHTML = '<li class="muted small">Your classified images will show up here.</li>';
    return;
  }
  history.forEach((h) => {
    const li = document.createElement("li");
    li.className = "item";
    li.title = "Click to see this result again";
    li.innerHTML = `<img src="${h.url}" alt="">
      <div class="cap"><b>${EMOJI[h.data.prediction]} ${h.data.prediction}</b><span class="mono">${Math.round(h.data.confidence)}%</span></div>`;
    li.onclick = () => {
      currentFile = h.file; currentUrl = h.url;
      preview.src = h.url; preview.hidden = false; $("dropEmpty").hidden = true;
      predictBtn.disabled = false;
      drawTiny(h.url);
      showResult(h.data);
    };
    ul.appendChild(li);
  });
}

// ---------- buttons ----------
predictBtn.addEventListener("click", classify);
$("clearBtn").addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  preview.hidden = true;
  preview.removeAttribute("src");
  $("dropEmpty").hidden = false;
  $("seesBox").hidden = true;
  predictBtn.disabled = true;
  errorEl.textContent = "";
});
$("clearHistory").addEventListener("click", () => { history = []; renderHistory(); });

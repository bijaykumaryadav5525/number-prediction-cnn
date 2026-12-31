const NAMES = {cnn: "CNN", ann: "ANN", perceptron: "Perceptron"};

/* ---------- model maths (same layers as the notebook) ---------- */
const cache = {};
const weights = n => cache[n] ||= MODELS[n].weights.map(w => ({
  shape: w.shape, d: new Float32Array(Uint8Array.from(atob(w.data), c => c.charCodeAt(0)).buffer)}));

function conv(x, size, ch, k, b) {            // 3x3, no padding, ReLU
  const out = k.shape[3], s = size - 2, y = new Float32Array(s * s * out);
  for (let r = 0; r < s; r++) for (let c = 0; c < s; c++) for (let f = 0; f < out; f++) {
    let v = b.d[f];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let q = 0; q < ch; q++)
      v += x[((r + i) * size + c + j) * ch + q] * k.d[((i * 3 + j) * ch + q) * out + f];
    y[(r * s + c) * out + f] = Math.max(0, v);
  }
  return y;
}
function pool(x, size, ch) {                  // 2x2 max pooling
  const s = size >> 1, y = new Float32Array(s * s * ch);
  for (let r = 0; r < s; r++) for (let c = 0; c < s; c++) for (let f = 0; f < ch; f++)
    y[(r * s + c) * ch + f] = Math.max(...[0, 1, 2, 3].map(n =>
      x[((2 * r + (n >> 1)) * size + 2 * c + (n & 1)) * ch + f]));
  return y;
}
function dense(x, k, b) {
  const [n, m] = k.shape, y = new Float32Array(b.d);
  for (let i = 0; i < n; i++) if (x[i]) for (let j = 0; j < m; j++) y[j] += x[i] * k.d[i * m + j];
  return y;
}
function predict(name, x) {
  const w = weights(name); let i = 0, maps = null;
  if (name === "cnn") {
    maps = conv(x, 28, 1, w[0], w[1]);
    x = pool(conv(pool(maps, 26, 32), 13, 32, w[2], w[3]), 11, 64);
    i = 4;
  }
  for (; i < w.length; i += 2) {
    x = dense(x, w[i], w[i + 1]);
    if (i + 2 < w.length) x = x.map(v => Math.max(0, v));
  }
  const top = Math.max(...x), e = [...x].map(v => Math.exp(v - top)), sum = e.reduce((a, v) => a + v);
  const p = e.map(v => v / sum);
  return {p, digit: p.indexOf(Math.max(...p)), maps};
}

/* ---------- make any picture look like MNIST ---------- */
function preprocess(rgba, w, h) {
  let g = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = (.299 * rgba[4*i] + .587 * rgba[4*i+1] + .114 * rgba[4*i+2]) / 255;
  const edge = [...g.filter((_, i) => i < w || i >= w * (h - 1) || i % w === 0 || i % w === w - 1)].sort();
  const bg = edge[edge.length >> 1];
  g = g.map(v => Math.max(0, bg > .5 ? bg - v : v - bg));   // ink becomes bright on black
  const max = g.reduce((a, v) => Math.max(a, v), 0);
  if (max < .15) return null;
  g = g.map(v => v / max < .2 ? 0 : v / max);
  let x0 = w, y0 = h, x1 = 0, y1 = 0;
  g.forEach((v, i) => { if (v) { const x = i % w, y = i / w | 0;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } });
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, k = 20 / Math.max(bw, bh);
  const nw = Math.max(1, Math.round(bw * k)), nh = Math.max(1, Math.round(bh * k));
  const small = [];
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {   // area average
    let sum = 0, n = 0;
    for (let v = y0 + Math.floor(y * bh / nh); v < y0 + Math.ceil((y + 1) * bh / nh); v++)
      for (let u = x0 + Math.floor(x * bw / nw); u < x0 + Math.ceil((x + 1) * bw / nw); u++) { sum += g[v * w + u]; n++; }
    small.push({x, y, v: sum / n});
  }
  const mass = small.reduce((a, q) => a + q.v, 0);
  const dx = Math.round(14 - small.reduce((a, q) => a + (q.x + .5) * q.v, 0) / mass);
  const dy = Math.round(14 - small.reduce((a, q) => a + (q.y + .5) * q.v, 0) / mass);
  const out = new Float32Array(784);
  for (const q of small) {
    const x = q.x + dx, y = q.y + dy;
    if (x >= 0 && x < 28 && y >= 0 && y < 28) out[y * 28 + x] = q.v;
  }
  return out;
}
if (typeof module !== "undefined") module.exports = {predict, preprocess};

/* ---------- screen ---------- */
if (typeof document !== "undefined") {
const $ = id => document.getElementById(id), log = [];
const pct = v => (v * 100).toFixed(2) + "%";
const table = rows => `<div class="scroll"><table>${rows.map((r, i) =>
  `<tr>${r.map(c => i ? `<td>${c}</td>` : `<th>${c}</th>`).join("")}</tr>`).join("")}</table></div>`;
const pad = $("pad"), pen = pad.getContext("2d");
let drawing = false, current = null;

function clearPad() { pen.fillStyle = "#fff"; pen.fillRect(0, 0, 280, 280); $("msg").textContent = ""; }
const at = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; };
function stroke(e) { if (!drawing) return; pen.lineTo(...at(e)); pen.stroke(); }
pad.onpointerdown = e => { drawing = true; pad.setPointerCapture(e.pointerId);
  Object.assign(pen, {lineWidth: 20, lineCap: "round", lineJoin: "round", strokeStyle: "#000"});
  pen.beginPath(); pen.moveTo(...at(e)); stroke(e); };
pad.onpointermove = stroke;
pad.onpointerup = pad.onpointercancel = () => drawing = false;
clearPad();

function paint(cv, data, size) {
  const c = cv.getContext("2d"), img = c.createImageData(size, size), max = Math.max(...data) || 1;
  data.forEach((v, i) => { const s = 255 - v / max * 255; img.data.set([s, s, s, 255], i * 4); });
  c.putImageData(img, 0, 0);
}
function run(source, w, h, label) {
  const k = Math.min(1, 280 / Math.max(w, h)), cv = document.createElement("canvas");
  cv.width = Math.max(1, Math.round(w * k)); cv.height = Math.max(1, Math.round(h * k));
  const c = cv.getContext("2d");
  c.fillStyle = "#fff"; c.fillRect(0, 0, cv.width, cv.height); c.drawImage(source, 0, 0, cv.width, cv.height);
  const x = preprocess(c.getImageData(0, 0, cv.width, cv.height).data, cv.width, cv.height);
  if (!x) { $("msg").textContent = "No digit found. Write or upload a darker, clearer number."; return; }
  $("msg").textContent = "";
  const res = Object.fromEntries(Object.keys(NAMES).map(n => [n, predict(n, x)]));
  paint($("seen"), x, 28);
  current = {label, image: $("seen").toDataURL(), res, truth: ""};
  log.push(current); $("truth").value = "";
  const r = res.cnn;
  $("digit").textContent = r.digit;
  $("conf").textContent = `${pct(r.p[r.digit])} confidence` + (r.p[r.digit] < .8 ? ". Unsure, check the other models." : "");
  $("bars").innerHTML = r.p.map((v, d) => `<div class="bar"><span>${d}</span><span><i style="width:${v * 100}%"></i></span><small>${pct(v)}</small></div>`).join("");
  $("maps").innerHTML = "";
  for (let f = 0; f < 32; f++) {
    const m = document.createElement("canvas"); m.width = m.height = 26; $("maps").append(m);
    paint(m, r.maps.filter((_, i) => i % 32 === f), 26);
  }
  render();
}

function analysis() {
  const names = Object.keys(NAMES);
  let html = "<h2>Test set results (10,000 images)</h2>" + table([["Model", "Accuracy", "Wrong", "Parameters", "This input"],
    ...names.map(n => { const m = MODELS[n], r = current?.res[n];
      return [NAMES[n], pct(m.accuracy), Math.round((1 - m.accuracy) * 1e4), m.params.toLocaleString(),
        r ? `${r.digit} (${pct(r.p[r.digit])})` : "no input yet"]; })]);
  html += "<h2>Correct share of each digit</h2>" + table([["Digit", ...names.map(n => NAMES[n])],
    ...[...Array(10).keys()].map(d => [d, ...names.map(n => { const row = MODELS[n].confusion[d];
      return pct(row[d] / row.reduce((a, v) => a + v)); })])]);
  for (const n of names) html += `<h2>${NAMES[n]} confusion matrix (row: actual, column: predicted)</h2>` +
    table([["", ...Array(10).keys()], ...MODELS[n].confusion.map((r, d) => [`<b>${d}</b>`, ...r.map((v, j) =>
      j === d ? `<b>${v}</b>` : v)])]);
  return html;
}
function tests() {
  if (!log.length) return "<p>No inputs tested yet. Predict a digit first.</p>";
  const known = log.filter(t => t.truth !== "");
  const score = known.length ? "<p>On inputs with a known answer: " + Object.keys(NAMES).map(n =>
    `${NAMES[n]} ${known.filter(t => t.res[n].digit === +t.truth).length}/${known.length}`).join(", ") + "</p>" : "";
  return score + table([["#", "Input", "Source", "Actual", ...Object.values(NAMES)], ...log.map((t, i) =>
    [i + 1, `<img src="${t.image}" width="42" alt="input">`, t.label, t.truth || "not set",
     ...Object.keys(NAMES).map(n => `${t.res[n].digit} (${pct(t.res[n].p[t.res[n].digit])})`)])]);
}
function render() {
  $("compare").innerHTML = analysis();
  $("sheet").innerHTML = "<h2>Your tests</h2>" + tests() + analysis();
}

for (let d = 0; d < 10; d++) $("truth").add(new Option(d, d));
$("truth").onchange = e => { if (current) { current.truth = e.target.value; render(); } };
$("go").onclick = () => run(pad, 280, 280, "drawn");
$("clear").onclick = clearPad;
function load(file) {
  if (!file) return;
  const img = new Image();
  img.onload = () => { $("preview").src = img.src; $("preview").hidden = false; run(img, img.width, img.height, "image"); };
  img.onerror = () => $("msg").textContent = "That file is not a readable image. Try a PNG or JPG.";
  img.src = URL.createObjectURL(file);
}
$("file").onchange = e => { load(e.target.files[0]); e.target.value = ""; };
$("drop").ondragover = e => e.preventDefault();
$("drop").ondrop = e => { e.preventDefault(); load(e.dataTransfer.files[0]); };
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("nav button").forEach(o => o.classList.toggle("on", o === b));
  document.querySelectorAll("section").forEach(s => s.hidden = s.id !== b.dataset.tab);
});
$("download").onclick = () => {
  const css = "body{font-family:sans-serif;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 8px;text-align:center}";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([`<!doctype html><meta charset="utf-8"><title>Digit report</title><style>${css}</style><h1>Digit recognition report</h1><p>${new Date().toLocaleString()}</p>${$("sheet").innerHTML}`], {type: "text/html"}));
  a.download = "digit_report.html"; a.click();
};
render();
}

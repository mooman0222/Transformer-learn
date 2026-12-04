// UIと可視化。モデル定義はmodel.jsから読み込む。
"use strict";

// 図版の配色はCSSの変数と揃える。canvasはCSS変数を直接読めないため、
// 同じ色をここで一元管理する。
const CHART = {
  grid: "#ddd4c3",
  axis: "#6f6758",
  ink: "#1f1c17",
  indigo: "#2f4d6e",
  accent: "#b03a1e",
  accentDeep: "#8c2b13",
  gold: "#7d5f1b",
  paper: "#fffdf8"
};
const CANVAS_FONT = '"Hiragino Kaku Gothic ProN", "Yu Gothic", "Noto Sans JP", sans-serif';

let P = initParams();
let m = {}, vv = {};
let trainStep = 0;
let lossHistory = [];
let training = false;
let lastSampleStep = -999;
// Web Workerで学習する場合の管理用。Workerが使えない環境では
// 従来どおりメインスレッドの scheduleChunk/doChunk にフォールバックする。
let trainWorker = null;
let useWorker = false;

const $ = id => document.getElementById(id);

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function setGenerationPlaceholder(text) {
  const out = $("genOutput");
  if (out && out.textContent.trim().charAt(0) === "（") out.textContent = text;
}

function updateStatus() {
  const chip = $("statusChip");
  const fill = $("statusFill");
  const cur = lossHistory.length ? lossHistory[lossHistory.length - 1] : null;
  const pct = Math.min(100, Math.round(trainStep / STEPS * 100));
  if (training) {
    chip.className = "chip live";
    chip.textContent = "学習中… " + pct + "%　ロス " + (cur !== null ? cur.toFixed(2) : "--");
    fill.style.width = pct + "%";
  } else if (trainStep >= STEPS) {
    chip.className = "chip done";
    chip.textContent = "学習完了　ロス " + (cur !== null ? cur.toFixed(2) : "--");
    fill.style.width = "100%";
  } else if (lossHistory.length === 0) {
    chip.className = "chip idle";
    chip.textContent = "準備中…";
    fill.style.width = "0%";
  } else {
    chip.className = "chip idle";
    chip.textContent = "停止中（" + pct + "%）";
    fill.style.width = pct + "%";
  }
  const btn = $("btnTrain");
  if (btn) btn.textContent = (trainStep === 0 && !training) ? "学習を始める" : "最初から学習し直す";
}

function renderBars(id, vec, vmax) {
  const box = $(id);
  box.innerHTML = "";
  for (let i = 0; i < vec.length; i++) {
    const d = document.createElement("div");
    d.className = "bar" + (vec[i] < 0 ? " neg" : "");
    const h = Math.max(3, Math.round(Math.abs(vec[i]) / vmax * 100));
    d.style.height = h + "%";
    d.title = vec[i].toFixed(3);
    box.appendChild(d);
  }
}

// canvasを表示サイズ×DPRで描き直す。固定幅のcanvasをCSSで縮小すると
// 文字まで小さくなるため、図版はコンテナ幅に合わせて描画する。
function fitCanvas(id, cssH) {
  const cv = $(id);
  const wrap = cv.parentElement;
  const cssW = Math.max(260, Math.floor(wrap.clientWidth));
  const dpr = window.devicePixelRatio || 1;
  const pixW = Math.round(cssW * dpr);
  const pixH = Math.round(cssH * dpr);
  if (cv.width !== pixW || cv.height !== pixH) {
    cv.width = pixW;
    cv.height = pixH;
  }
  cv.style.width = cssW + "px";
  cv.style.height = cssH + "px";
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  return { ctx, W: cssW, H: cssH };
}

function randomEmb(which) {
  let ch = VOCAB[Math.floor(Math.random() * (VOCAB.length - 1)) + 1];
  $(which === 1 ? "embChar1" : "embChar2").value = ch;
  updateEmbedding();
}

function updateEmbedding() {
  const c1 = Array.from($("embChar1").value)[0] || "ん";
  const c2 = Array.from($("embChar2").value)[0] || "に";
  const id1 = TOK[c1], id2 = TOK[c2];
  $("embLabel1").textContent = c1;
  $("embLabel2").textContent = c2;
  $("embRankFor").textContent = c1;
  if (id1 === undefined || id2 === undefined) {
    $("embSim").textContent = "--";
    $("embSimNote").textContent = "この文字は学習データにないので、代わりに「空白」として表示しています。ひらがなで入力してみてください。";
    // 古い表示が残らないよう、棒グラフとランキングをクリアする
    $("embBars1").innerHTML = "";
    $("embBars2").innerHTML = "";
    $("embRank").innerHTML = "";
    return;
  }
  const v1 = P.wte[id1], v2 = P.wte[id2];
  let vmax = 1e-9;
  for (let i = 0; i < D; i++) vmax = Math.max(vmax, Math.abs(v1[i]), Math.abs(v2[i]));
  renderBars("embBars1", v1, vmax);
  renderBars("embBars2", v2, vmax);
  const sim = cosine(v1, v2);
  $("embSim").textContent = sim.toFixed(2);
  const trained = trainStep >= STEPS;
  $("embSimNote").textContent = trained
    ? "学習済み！ この数値には「文字の使われ方の似ている度」が現れています。"
    : "まだ学習中なので、この数字はデタラメに近いです。学習が進むと意味が出てきます。";
  const ranked = [];
  for (const ch of VOCAB) {
    if (ch === " " || ch === c1) continue;
    ranked.push([ch, cosine(v1, P.wte[TOK[ch]])]);
  }
  ranked.sort((a, b) => b[1] - a[1]);
  const box = $("embRank");
  box.innerHTML = "";
  for (let i = 0; i < Math.min(5, ranked.length); i++) {
    const row = document.createElement("div");
    row.className = "rankrow";
    const w = Math.max(4, Math.round(Math.max(0, ranked[i][1]) * 100));
    row.innerHTML = '<span class="char">' + escapeHtml(ranked[i][0]) + '</span>' +
      '<div class="track"><div class="fill" style="width:' + w + '%"></div></div>' +
      '<span class="val">' + ranked[i][1].toFixed(2) + '</span>';
    box.appendChild(row);
  }
}

const POS_OPTIONS = [];
for (let i = 0; i < TL; i++) POS_OPTIONS.push('<option value="' + i + '">位置' + i + '</option>');
$("posA").innerHTML = POS_OPTIONS.join("");
$("posB").innerHTML = POS_OPTIONS.join("");
$("posA").value = 0;
$("posB").value = 5;

function drawPosCurves() {
  const { ctx, W, H } = fitCanvas("posCanvas", 240);
  const padL = 34, padR = 18, padT = 20, padB = 40;
  const tw = W - padL - padR, th = H - padT - padB;
  const X = t => padL + (t / 11) * tw;
  const Y = v => padT + (1 - (v + 1) / 2) * th;
  ctx.font = "12px " + CANVAS_FONT;
  ctx.strokeStyle = CHART.grid;
  ctx.fillStyle = CHART.axis;
  for (let i = 0; i <= 4; i++) {
    const v = -1 + i * 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, Y(v));
    ctx.lineTo(W - padR, Y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(1), 4, Y(v) + 4);
  }
  // 各位置の目盛り。位置ごとに数字が変わることを読み取りやすくする。
  ctx.font = "10px " + CANVAS_FONT;
  for (let t = 0; t <= 11; t++) {
    ctx.beginPath();
    ctx.moveTo(X(t), H - padB);
    ctx.lineTo(X(t), H - padB + 4);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(String(t), X(t), H - padB + 17);
  }
  ctx.textAlign = "left";
  ctx.font = "12px " + CANVAS_FONT;
  ctx.fillText("場所 →", W - padR - 40, H - 6);
  const curves = [
    { f: t => Math.sin(2 * Math.PI * t / 6), c: CHART.indigo, label: "サイン波（周期6）" },
    { f: t => Math.cos(2 * Math.PI * t / 6), c: CHART.accent, label: "コサイン波（周期6）" },
    { f: t => Math.sin(2 * Math.PI * t / 3), c: CHART.gold, label: "サイン波（周期3）" }
  ];
  for (const cu of curves) {
    ctx.strokeStyle = cu.c;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let t = 0; t <= 11; t += 0.25) {
      const x = X(t), y = Y(cu.f(t));
      if (t === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  const pos = parseInt($("posSlider").value);
  ctx.strokeStyle = "rgba(31,28,23,0.4)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(X(pos), padT);
  ctx.lineTo(X(pos), H - padB);
  ctx.stroke();
  ctx.setLineDash([]);
  for (const cu of curves) {
    ctx.fillStyle = cu.c;
    ctx.beginPath();
    ctx.arc(X(pos), Y(cu.f(pos)), 5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = CHART.ink;
  ctx.fillText("いま選んでいる場所: 位置" + pos, padL, H - 6);
}

function drawWpeHeatmap() {
  const { ctx, W, H } = fitCanvas("wpeCanvas", 250);
  const padL = 56, padT = 12;
  const cellW = (W - padL - 14) / 32, cellH = (H - padT - 14) / TL;
  let vmax = 1e-9;
  for (let t = 0; t < TL; t++) for (let i = 0; i < D; i++) vmax = Math.max(vmax, Math.abs(P.wpe[t][i]));
  ctx.font = "12px " + CANVAS_FONT;
  ctx.fillStyle = CHART.axis;
  for (let t = 0; t < TL; t++) ctx.fillText("位置" + t, 6, padT + t * cellH + cellH * 0.7);
  for (let t = 0; t < TL; t++) for (let i = 0; i < D; i++) {
    const v = P.wpe[t][i];
    const a = Math.min(1, Math.abs(v) / vmax);
    const c = v >= 0 ? "47,77,110" : "176,58,30";
    ctx.fillStyle = "rgba(" + c + "," + (0.06 + 0.9 * a) + ")";
    ctx.fillRect(padL + i * cellW + 0.5, padT + t * cellH + 0.5, cellW - 1, cellH - 1);
  }
}

function updatePosition() {
  drawPosCurves();
  drawWpeHeatmap();
  const ch = Array.from($("posChar").value)[0] || "ん";
  const id = TOK[ch];
  const pa = parseInt($("posA").value), pb = parseInt($("posB").value);
  // キャプションは入力した文字に追従させる（固定文言のままだと別の文字を
  // 選んだときに「ん」と表示され、表示が食い違う）。
  $("posCapA").textContent = "場所" + pa + "の「" + ch + "」";
  $("posCapB").textContent = "場所" + pb + "の「" + ch + "」";
  if (id === undefined) {
    $("posMsg").textContent = "この文字は学習データにないので表示できません。ひらがなで入力してみてください。";
    // 古い表示が残らないよう、棒グラフをクリアする
    $("posBarsA").innerHTML = "";
    $("posBarsB").innerHTML = "";
    return;
  }
  const base = P.wte[id];
  const va = new Float64Array(D), vb = new Float64Array(D);
  for (let i = 0; i < D; i++) { va[i] = base[i] + P.wpe[pa][i]; vb[i] = base[i] + P.wpe[pb][i]; }
  let vmax = 1e-9;
  for (let i = 0; i < D; i++) vmax = Math.max(vmax, Math.abs(va[i]), Math.abs(vb[i]));
  renderBars("posBarsA", va, vmax);
  renderBars("posBarsB", vb, vmax);
  const sim = cosine(va, vb);
  const simText = "（似ている度 " + sim.toFixed(2) + "）。";
  if (pa === pb) {
    $("posMsg").textContent = "「" + ch + "」は場所" + pa + "と場所" + pb + "が同じなので、数字の組も同じです" + simText + "場所を変えると、数字の組が変わります。";
  } else {
    $("posMsg").textContent = "「" + ch + "」は場所" + pa + "と場所" + pb + "で、数字の組がこれだけちがいます" + simText + "同じ文字でも、場所が変われば別のものとして扱われます。";
  }
}

let attGrid = null, attChars = [];
let attGeom = { cell: 38, padL: 36, padT: 32 };

function drawAttention() {
  const text = $("attText").value;
  const layer = parseInt($("attLayer").value);
  const headMode = $("attHead").value;
  const chars = Array.from(text);
  if (chars.length === 0) { chars.push(" "); }
  const toks = [];
  let skipped = 0;
  for (const ch of chars) {
    const id = TOK[ch];
    if (id === undefined) { skipped++; toks.push(TOK[" "]); }
    else toks.push(id);
  }
  const extra = toks.length > TL;
  if (toks.length > TL) toks.length = TL;
  const T = toks.length;
  $("attWarn").textContent = (skipped > 0 ? "ひらがな以外の文字は「空白」として表示しています。 " : "") +
    (extra ? "長いので最初の12文字だけ表示しています。 " : "");
  const fwd = forward(P, [toks]);
  const probs = fwd.caches[layer].att.probs[0];
  const grid = [];
  if (headMode === "avg") {
    for (let i = 0; i < T; i++) {
      grid.push(new Float64Array(T));
      for (let j = 0; j <= i; j++) {
        let s = 0;
        for (let hd = 0; hd < H; hd++) s += probs[hd][i][j];
        grid[i][j] = s / H;
      }
    }
  } else {
    const hd = parseInt(headMode);
    for (let i = 0; i < T; i++) grid.push(probs[hd][i].slice());
  }
  attGrid = grid;
  attChars = toks.map(id => VOCAB[id]);

  const cv = $("attCanvas");
  const padL = 36, padT = 32;
  // 画面幅に収まるマス目サイズにする（文字を縮小せず読めるように）。
  const wrapW = cv.parentElement.clientWidth;
  // 狭い画面でも横スクロールにならないよう、マス目を縮める。
  const cell = Math.max(12, Math.min(46, Math.floor((wrapW - padL - 10) / T)));
  const cw = padL + T * cell + 10, ch = padT + T * cell + 10;
  attGeom = { cell, padL, padT };
  const dpr = window.devicePixelRatio || 1;
  cv.width = cw * dpr;
  cv.height = ch * dpr;
  cv.style.width = cw + "px";
  cv.style.height = ch + "px";
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  ctx.font = (cell < 24 ? 11 : (cell < 32 ? 12 : 14)) + "px " + CANVAS_FONT;
  ctx.fillStyle = CHART.axis;
  ctx.textAlign = "center";
  for (let i = 0; i < T; i++) {
    ctx.fillText(attChars[i], padL + i * cell + cell / 2, 20);
    ctx.textAlign = "right";
    ctx.fillText(attChars[i], padL - 8, padT + i * cell + cell / 2 + 4);
    ctx.textAlign = "center";
  }
  ctx.textAlign = "left";
  ctx.fillStyle = CHART.axis;
  ctx.font = "11px " + CANVAS_FONT;
  // grid[i][j]を行=i(注目する側=縦)、列=j(注目される側=横)に描いているため、
  // 横軸=注目される側、縦軸=注目する側と表記する。
  ctx.fillText("注目される側 →", padL, ch - 2);
  ctx.save();
  ctx.translate(8, padT + T * cell - 4);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("注目する側 →", 0, 0);
  ctx.restore();
  for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
    const x = padL + j * cell, y = padT + i * cell;
    if (j > i) {
      // 未来の文字は斜線で「まだ見えない」ことを示す。
      ctx.fillStyle = "#f1eadd";
      ctx.fillRect(x, y, cell, cell);
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, y, cell, cell);
      ctx.clip();
      ctx.strokeStyle = "rgba(181,170,149,0.5)";
      ctx.lineWidth = 1;
      for (let k = -cell; k < cell; k += 7) {
        ctx.beginPath();
        ctx.moveTo(x + k, y + cell);
        ctx.lineTo(x + k + cell, y);
        ctx.stroke();
      }
      ctx.restore();
      continue;
    }
    const v = grid[i][j];
    // 注目度0（生成り）→1（朱）へ連続的に変化させる。
    const r = Math.round(244 + (140 - 244) * v);
    const g = Math.round(236 + (43 - 236) * v);
    const b = Math.round(223 + (19 - 223) * v);
    ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")";
    ctx.fillRect(x, y, cell, cell);
    if (v > 0.18 && cell >= 20) {
      const bright = v > 0.5;
      // 中間色でも読めるよう、文字色と反対の縁取りを薄く入れる。
      const pctSize = cell < 26 ? 9 : 11;
      ctx.font = "700 " + pctSize + "px " + CANVAS_FONT;
      ctx.textAlign = "center";
      ctx.lineWidth = cell < 32 ? 2.5 : 3;
      ctx.strokeStyle = bright ? "rgba(31,28,23,0.55)" : "rgba(255,253,248,0.8)";
      ctx.strokeText(Math.round(v * 100) + "%", x + cell / 2, y + cell / 2 + 4);
      ctx.fillStyle = bright ? "#fff8ee" : CHART.ink;
      ctx.fillText(Math.round(v * 100) + "%", x + cell / 2, y + cell / 2 + 4);
      ctx.textAlign = "left";
    }
  }
  ctx.strokeStyle = CHART.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= T; i++) {
    ctx.beginPath();
    ctx.moveTo(padL + i * cell, padT);
    ctx.lineTo(padL + i * cell, padT + T * cell);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(padL, padT + i * cell);
    ctx.lineTo(padL + T * cell, padT + i * cell);
    ctx.stroke();
  }
  const list = $("attTopList");
  list.innerHTML = "";
  for (let i = 0; i < T; i++) {
    let best = 0;
    for (let j = 0; j <= i; j++) if (grid[i][j] > grid[i][best]) best = j;
    const row = document.createElement("div");
    row.className = "rankrow";
    const w = Math.round(grid[i][best] * 100);
    row.innerHTML = '<span class="who"><span class="char">' + escapeHtml(attChars[i]) + '</span>' +
      'は「<b>' + escapeHtml(attChars[best]) + '</b>」に注目</span>' +
      '<div class="track"><div class="fill" style="width:' + w + '%"></div></div>' +
      '<span class="val">' + Math.round(grid[i][best] * 100) + '%</span>';
    list.appendChild(row);
  }
}

const tip = $("tooltip");
$("attCanvas").addEventListener("mousemove", ev => {
  if (!attGrid) return;
  const cv = $("attCanvas");
  const rect = cv.getBoundingClientRect();
  const cell = attGeom.cell, padL = attGeom.padL, padT = attGeom.padT;
  // rectはCSSピクセル基準なので、padL/cellもCSSピクセルで計算する(DPRで割らない)。
  // cv.widthはdeviceピクセル(幅×DPR)のため、ツールチップ判定には使わない。
  const x = ev.clientX - rect.left - padL;
  const y = ev.clientY - rect.top - padT;
  const j = Math.floor(x / cell), i = Math.floor(y / cell);
  const T = attGrid.length;
  if (i < 0 || i >= T || j < 0 || j >= T) { tip.style.display = "none"; return; }
  if (j > i) {
    tip.textContent = "未来の文字は見えない（注目できない）";
  } else {
    tip.textContent = "「" + attChars[i] + "」は「" + attChars[j] + "」に " + Math.round(attGrid[i][j] * 100) + "% 注目";
  }
  tip.style.display = "block";
  tip.style.left = (ev.clientX + 14) + "px";
  tip.style.top = (ev.clientY + 14) + "px";
});
$("attCanvas").addEventListener("mouseleave", () => { tip.style.display = "none"; });

function drawLossChart() {
  const { ctx, W, H } = fitCanvas("lossChart", window.innerWidth < 640 ? 260 : 310);
  const padL = 46, padR = 18, padT = 18, padB = 42;
  const tw = W - padL - padR, th = H - padT - padB;
  let yMax = Math.max(3.6, ...lossHistory, 0.1);
  const Y = v => padT + (1 - v / yMax) * th;
  ctx.font = "12px " + CANVAS_FONT;
  ctx.strokeStyle = CHART.grid;
  ctx.fillStyle = CHART.axis;
  for (let i = 0; i <= 4; i++) {
    const v = yMax * i / 4;
    ctx.beginPath();
    ctx.moveTo(padL, Y(v));
    ctx.lineTo(W - padR, Y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(1), 6, Y(v) + 4);
  }
  const randLine = Math.log(V);
  if (randLine < yMax) {
    ctx.strokeStyle = "rgba(125,95,27,0.75)";
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(padL, Y(randLine));
    ctx.lineTo(W - padR, Y(randLine));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = CHART.gold;
    ctx.fillText("デタラメ予測ライン " + randLine.toFixed(1), padL + 6, Y(randLine) - 7);
  }
  if (lossHistory.length > 1) {
    const lastX = padL + ((lossHistory.length - 1) / (STEPS - 1)) * tw;
    // 折れ線の下を淡く塗り、ロスの下がり方を面として見せる。
    ctx.beginPath();
    ctx.moveTo(padL, Y(0));
    for (let i = 0; i < lossHistory.length; i++) {
      const x = padL + (i / (STEPS - 1)) * tw;
      const y = Y(Math.min(lossHistory[i], yMax));
      ctx.lineTo(x, y);
    }
    ctx.lineTo(lastX, Y(0));
    ctx.closePath();
    ctx.fillStyle = "rgba(47,77,110,0.07)";
    ctx.fill();
    ctx.strokeStyle = CHART.indigo;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < lossHistory.length; i++) {
      const x = padL + (i / (STEPS - 1)) * tw;
      const y = Y(Math.min(lossHistory[i], yMax));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  if (lossHistory.length) {
    ctx.fillStyle = CHART.accent;
    const x = padL + ((lossHistory.length - 1) / (STEPS - 1)) * tw;
    const y = Y(Math.min(lossHistory[lossHistory.length - 1], yMax));
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = CHART.axis;
  ctx.font = "10px " + CANVAS_FONT;
  ctx.textAlign = "center";
  for (const s of [0, 400, STEPS]) {
    const x = padL + (s / STEPS) * tw;
    ctx.fillText(String(s), x, H - padB + 16);
  }
  ctx.textAlign = "left";
  ctx.font = "12px " + CANVAS_FONT;
  ctx.fillText("学習ステップ →", padL + tw - 88, H - 6);
}

function pushSampleLog(step, text) {
  const box = $("sampleLog");
  const div = document.createElement("div");
  // 生成結果には入力した種（こんにちは）も含まれるため、続きだけを表示する。
  div.innerHTML = "<b>step " + step + "</b>: 「こんにちは」→ " + escapeHtml(text.slice(5));
  box.insertBefore(div, box.firstChild);
  while (box.children.length > 6) box.removeChild(box.lastChild);
}

function addSampleLog() {
  const text = generate(P, [TOK["こ"], TOK["ん"], TOK["に"], TOK["ち"], TOK["は"]], 14, 0.7);
  pushSampleLog(trainStep, text);
}

function updateStatUI() {
  $("curStep").textContent = trainStep;
  $("curLoss").textContent = lossHistory.length ? lossHistory[lossHistory.length - 1].toFixed(2) : "--";
  drawLossChart();
}

let chunkScheduled = false;

function scheduleChunk() {
  if (chunkScheduled) return;
  chunkScheduled = true;
  requestAnimationFrame(doChunk);
}

function doChunk() {
  chunkScheduled = false;
  if (!training) return;
  const CHUNK = 12;
  try {
    for (let i = 0; i < CHUNK && training && trainStep < STEPS; i++) {
      const { x, y } = sampleBatch();
      const lr = LR0 * 0.5 * (1 + Math.cos(Math.PI * (trainStep + 1) / STEPS));
      const fwd = forward(P, x);
      const { G, loss } = backward(P, fwd, x, y);
      const n = gradNorm(G);
      if (n > 1) scaleGrads(G, 1 / n);
      adamUpdate(P, G, m, vv, lr, trainStep + 1);
      trainStep++;
      lossHistory.push(loss);
    }
    if (trainStep - lastSampleStep >= 80) {
      lastSampleStep = trainStep;
      addSampleLog();
    }
  } catch (e) {
    console.error("学習処理でエラーが発生しました:", e);
    training = false;
    $("btnStop").disabled = true;
    const chip = $("statusChip");
    chip.className = "chip error";
    chip.textContent = "学習でエラーが発生しました。ページを再読み込みしてください。";
    return;
  }
  updateStatUI();
  updateStatus();
  if (trainStep >= STEPS) {
    training = false;
    $("btnStop").disabled = true;
    updateStatus();
    setGenerationPlaceholder("（学習が終わりました。生成してみてください）");
    refreshDemos();
    return;
  }
  scheduleChunk();
}

function handleWorkerMessage(ev) {
  const msg = (ev && ev.data) || {};
  if (msg.type === "progress") {
    trainStep = msg.step;
    if (msg.losses && msg.losses.length) {
      for (const v of msg.losses) lossHistory.push(v);
    }
    updateStatUI();
    updateStatus();
  } else if (msg.type === "snapshot") {
    trainStep = msg.step;
    if (msg.P) {
      P = msg.P;
      try { updateEmbedding(); } catch (e) { console.error("Embedding描画エラー:", e); }
      try { updatePosition(); } catch (e) { console.error("位置情報描画エラー:", e); }
      try { drawAttention(); } catch (e) { console.error("Attention描画エラー:", e); }
      try { drawPrediction(); } catch (e) { console.error("予測描画エラー:", e); }
    }
    updateStatUI();
    updateStatus();
  } else if (msg.type === "sample") {
    pushSampleLog(msg.step, msg.text);
  } else if (msg.type === "done") {
    trainStep = msg.step;
    training = false;
    $("btnStop").disabled = true;
    updateStatUI();
    setGenerationPlaceholder("（学習が終わりました。生成してみてください）");
    refreshDemos();
  } else if (msg.type === "error") {
    console.error("学習Workerでエラーが発生しました:", msg.message);
    // Workerが使えない・壊れた場合はメインスレッド学習にフォールバックする
    useWorker = false;
    try { if (trainWorker) trainWorker.terminate(); } catch (e) { /* ignore */ }
    trainWorker = null;
    if (training && trainStep < STEPS) scheduleChunk();
    else {
      training = false;
      $("btnStop").disabled = true;
      const chip = $("statusChip");
      chip.className = "chip error";
      chip.textContent = "学習でエラーが発生しました。ページを再読み込みしてください。";
    }
  }
}

function setupTrainWorker() {
  try {
    if (typeof Worker === "undefined") return false;
    const w = new Worker("worker.js");
    w.onmessage = handleWorkerMessage;
    w.onerror = function (e) {
      console.error("学習Workerの起動に失敗しました。メインスレッドにフォールバックします:", e);
      handleWorkerMessage({ data: { type: "error", message: (e && e.message) || "Worker error" } });
    };
    trainWorker = w;
    useWorker = true;
    return true;
  } catch (e) {
    console.error("Workerを作成できないためメインスレッドで学習します:", e);
    trainWorker = null;
    useWorker = false;
    return false;
  }
}

function resumeTrainingIfNeeded() {
  // Worker学習中はバックグラウンドでも継続するため再スケジュール不要。
  // メインスレッド学習時のみrAFを再開する。
  if (useWorker) return;
  if (training && trainStep < STEPS && !document.hidden) {
    scheduleChunk();
  }
}

function startTraining() {
  const wasWorker = useWorker && trainWorker;
  stopTraining();
  // Worker学習ではパラメータ実体はWorker側で初期化され、
  // snapshotメッセージでメイン側のPに反映される。
  // フォールバック時は従来どおりメイン側で初期化する。
  if (!wasWorker) {
    P = initParams();
    m = {};
    vv = {};
  }
  trainStep = 0;
  lossHistory = [];
  lastSampleStep = -999;
  $("sampleLog").innerHTML = '<div class="muted">学習を始めると、ここにその時点で生成した文章が記録されます。</div>';
  $("genOutput").textContent = "（学習中です。少し待ってから生成してみてください）";
  training = true;
  $("btnStop").disabled = false;
  updateStatUI();
  updateStatus();
  if (wasWorker) trainWorker.postMessage({ type: "start" });
  else scheduleChunk();
}

function stopTraining() {
  const wasTraining = training;
  training = false;
  if (useWorker && trainWorker) {
    try { trainWorker.postMessage({ type: "stop" }); } catch (e) { /* ignore */ }
  }
  $("btnStop").disabled = true;
  updateStatus();
  if (wasTraining) setGenerationPlaceholder("（学習を止めました。この時点のモデルで生成できます）");
}

function refreshDemos() {
  updateEmbedding();
  updatePosition();
  drawAttention();
  drawPrediction();
  updateStatus();
}

// STEP 4: 次の文字の確率を出す。forward の最後の位置のロジットを、
// 温度つきソフトマックスで確率に変え、上位10文字を棒で表示する。
function softmaxWithTemp(logits, temp) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) mx = Math.max(mx, logits[i] / temp);
  let sum = 0;
  const probs = new Float64Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = Math.exp(logits[i] / temp - mx);
    sum += probs[i];
  }
  for (let i = 0; i < logits.length; i++) probs[i] /= sum;
  return probs;
}

function nextCharProbs(text, temp) {
  const toks = [];
  for (const ch of Array.from(text)) toks.push(TOK[ch] === undefined ? TOK[" "] : TOK[ch]);
  if (toks.length === 0) toks.push(TOK[" "]);
  const seq = toks.slice(-TL);
  const fwd = forward(P, [seq]);
  return softmaxWithTemp(fwd.logits[0][seq.length - 1], temp);
}

function drawPrediction() {
  const text = $("predText").value;
  const temp = parseFloat($("predTemp").value);
  $("predTempVal").textContent = temp.toFixed(2);
  const probs = nextCharProbs(text, temp);
  const items = [];
  for (let i = 0; i < V; i++) items.push([i, probs[i]]);
  items.sort((a, b) => b[1] - a[1]);
  const top = items.slice(0, 10);
  const pMax = Math.max(top[0][1], 1e-9);
  const box = $("predBars");
  box.innerHTML = "";
  for (const item of top) {
    const id = item[0], p = item[1];
    const ch = VOCAB[id] === " " ? "空白" : VOCAB[id];
    const row = document.createElement("div");
    row.className = "rankrow";
    row.innerHTML = '<span class="char pred">' + escapeHtml(ch) + '</span>' +
      '<div class="track"><div class="fill" style="width:' + Math.max(2, Math.round(p / pMax * 100)) + '%"></div></div>' +
      '<span class="val">' + (p * 100).toFixed(1) + '%</span>';
    box.appendChild(row);
  }
  const topId = top[0][0], topP = top[0][1];
  const topCh = VOCAB[topId] === " " ? "空白" : VOCAB[topId];
  $("predNote").textContent = trainStep >= STEPS
    ? "いまのモデルでは「" + topCh + "」が " + (topP * 100).toFixed(1) + "% で1位です（温度 " + temp.toFixed(2) + "）。"
    : "まだ学習中なので、確率はデタラメに近いです。学習が終わると、上の棒がはっきり偏ってきます。";
}

function doGenerate(again) {
  const seed = $("genSeed").value;
  const temp = parseFloat($("predTemp").value);
  const toks = [];
  for (const ch of Array.from(seed)) {
    const id = TOK[ch];
    toks.push(id === undefined ? TOK[" "] : id);
  }
  if (toks.length === 0) toks.push(TOK[" "]);
  const text = generate(P, toks, 22, temp);
  const out = $("genOutput");
  // seedはユーザ入力なので必ずエスケープする(XSS対策)。
  // 生成文は語彙内の文字のみだが念のためエスケープする。
  const seedLen = Array.from(seed).length;
  out.innerHTML = '<span class="seed">' + escapeHtml(seed) + '</span>' + escapeHtml(text.slice(seedLen));
  const cur = lossHistory.length ? lossHistory[lossHistory.length - 1].toFixed(2) : "--";
  const state = trainStep >= STEPS
    ? "学習済みモデルで生成しました。"
    : (trainStep === 0
      ? "まだ学習していないので、結果はデタラメです。数秒待つか、学習の章で学習し直してください。"
      : "まだ学習途中（ロス " + cur + "）です。学習が終わると結果が変わります。");
  $("genNote").textContent = state + " 温度 " + temp.toFixed(2) + "（低いほど堅実、高いほど自由）";
}

$("embChar1").addEventListener("input", updateEmbedding);
$("embChar2").addEventListener("input", updateEmbedding);
$("posSlider").addEventListener("input", updatePosition);
$("posChar").addEventListener("input", updatePosition);
$("posA").addEventListener("change", updatePosition);
$("posB").addEventListener("change", updatePosition);
$("attText").addEventListener("input", drawAttention);
$("attLayer").addEventListener("change", drawAttention);
$("attHead").addEventListener("change", drawAttention);
$("predText").addEventListener("input", drawPrediction);
$("predTemp").addEventListener("input", drawPrediction);
$("genSeed").addEventListener("keydown", ev => { if (ev.key === "Enter") doGenerate(); });

// ボタンのクリックもここで一括して割り当てる（HTML側にはスクリプトを書かない）。
$("btnReadIntro").addEventListener("click", () => $("intro").scrollIntoView());
$("btnGotoStep5").addEventListener("click", () => $("step5").scrollIntoView());
$("btnRandomEmb1").addEventListener("click", () => randomEmb(1));
$("btnRandomEmb2").addEventListener("click", () => randomEmb(2));
$("btnShowAtt").addEventListener("click", drawAttention);
$("btnTrain").addEventListener("click", startTraining);
$("btnStop").addEventListener("click", stopTraining);
$("btnGenerate").addEventListener("click", () => doGenerate());
$("btnGenerateAgain").addEventListener("click", () => doGenerate(true));

try { updateEmbedding(); } catch (e) { console.error("Embedding描画エラー:", e); }
try { updatePosition(); } catch (e) { console.error("位置情報描画エラー:", e); }
try { drawAttention(); } catch (e) { console.error("Attention描画エラー:", e); }
try { drawPrediction(); } catch (e) { console.error("予測描画エラー:", e); }
try { updateStatUI(); } catch (e) { console.error("ロスチャート描画エラー:", e); }
try { updateStatus(); } catch (e) { console.error("ステータス表示エラー:", e); }

// 目次レールの現在地をハイライトする。見出しの位置から現在の章を決める。
(function setupRailHighlight() {
  const links = Array.from(document.querySelectorAll(".rail-nav a"));
  if (!links.length) return;
  const byId = new Map(links.map(a => [a.getAttribute("href").slice(1), a]));
  const sections = Array.from(document.querySelectorAll(".content > section"));
  let ticking = false;
  const update = () => {
    ticking = false;
    const line = window.scrollY + 220;
    let current = sections[0];
    for (const sec of sections) {
      const top = sec.getBoundingClientRect().top + window.scrollY;
      if (top <= line) current = sec;
    }
    links.forEach(a => a.classList.toggle("is-active", a === byId.get(current.id)));
  };
  window.addEventListener("scroll", () => {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(update);
    }
  }, { passive: true });
  window.addEventListener("resize", update);
  update();
})();

// 学習用Workerをworker.jsから起動する。使えない環境ではメインスレッドにフォールバックする。
// ページを開いたら自動で学習を始める。STEP 1〜4 は学習済みの数字を見せる。
try { setupTrainWorker(); } catch (e) { console.error("Worker初期化エラー:", e); }
setTimeout(() => {
  if (!training && trainStep === 0) startTraining();
}, 600);
// 画面幅が変わったら図版だけ描き直す（文字サイズを保つ）。
let canvasResizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(canvasResizeTimer);
  canvasResizeTimer = setTimeout(() => {
    try { updatePosition(); } catch (e) { console.error("位置情報描画エラー:", e); }
    try { drawLossChart(); } catch (e) { console.error("ロスチャート描画エラー:", e); }
    try { drawAttention(); } catch (e) { console.error("Attention描画エラー:", e); }
  }, 150);
});
window.addEventListener("pageshow", resumeTrainingIfNeeded);
document.addEventListener("visibilitychange", resumeTrainingIfNeeded);

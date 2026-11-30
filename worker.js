// 学習専用Worker。model.jsを読み込み、UIスレッドとは postMessage だけで通信する。
"use strict";
importScripts("model.js");
let wP = null, wm = {}, wvv = {};
let wStep = 0, wTraining = false, wLastSample = -999;
// start/stopが連続した場合に旧スケジュール分のチャンクが
// 新しい学習に混ざらないよう、世代カウンタで無効化する。
let wRun = 0;
const WCHUNK = 12;

function wChunk(run) {
  if (run !== wRun || !wTraining) return;
  const losses = [];
  try {
    for (let i = 0; i < WCHUNK && wTraining && wStep < STEPS; i++) {
      const b = sampleBatch();
      const lr = LR0 * 0.5 * (1 + Math.cos(Math.PI * (wStep + 1) / STEPS));
      const fwd = forward(wP, b.x);
      const r = backward(wP, fwd, b.x, b.y);
      const n = gradNorm(r.G);
      if (n > 1) scaleGrads(r.G, 1 / n);
      adamUpdate(wP, r.G, wm, wvv, lr, wStep + 1);
      wStep++;
      losses.push(r.loss);
    }
  } catch (e) {
    postMessage({ type: "error", message: String((e && e.message) || e) });
    wTraining = false;
    return;
  }
  if (losses.length) postMessage({ type: "progress", step: wStep, losses });
  if (wStep - wLastSample >= 80 || wStep >= STEPS) {
    wLastSample = wStep;
    let text = "";
    try {
      text = generate(wP, [TOK["こ"], TOK["ん"], TOK["に"], TOK["ち"], TOK["は"]], 14, 0.7);
    } catch (e) { text = ""; }
    postMessage({ type: "snapshot", step: wStep, P: wP });
    if (text) postMessage({ type: "sample", step: wStep, text });
  }
  if (wStep >= STEPS) {
    wTraining = false;
    postMessage({ type: "done", step: wStep });
    return;
  }
  setTimeout(function () { wChunk(run); }, 0);
}

onmessage = function (ev) {
  const msg = (ev && ev.data) || {};
  if (msg.type === "start") {
    wP = initParams();
    wm = {};
    wvv = {};
    wStep = 0;
    wLastSample = -999;
    wTraining = true;
    wRun++;
    const run = wRun;
    postMessage({ type: "snapshot", step: 0, P: wP });
    setTimeout(function () { wChunk(run); }, 0);
  } else if (msg.type === "stop") {
    wTraining = false;
    wRun++;
  }
};

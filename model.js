// Transformerモデル。app.js（UI）とworker.js（学習）の両方から読み込む。
"use strict";

const TRAIN_TEXT = "おはよう こんにちは こんばんは おやすみ おはよう こんにちは こんばんは おやすみ ありがとう さようなら ありがとう さようなら すごい たのしい うれしい すごい たのしい うれしい がんばれ がんばって やったね なるほど どうして がんばれ がんばって やったね なるほど どうして きょうは あしたは たのしい きょうは あしたは すごい おいしい うれしい さようなら";

const VOCAB = Array.from(new Set(Array.from(TRAIN_TEXT))).sort();
const TOK = {};
for (let i = 0; i < VOCAB.length; i++) TOK[VOCAB[i]] = i;
const TRAIN_TOKENS = Array.from(TRAIN_TEXT).map(c => TOK[c]);
const V = VOCAB.length;
const D = 32, H = 2, DH = 16, L = 2, TL = 12, BATCH = 8, EPS = 1e-5, STEPS = 800, LR0 = 1.5e-3;

function zeros(r, c) {
  const a = new Array(r);
  for (let i = 0; i < r; i++) a[i] = new Float64Array(c);
  return a;
}
function zeros3(B, T, d) {
  const a = new Array(B);
  for (let bb = 0; bb < B; bb++) {
    a[bb] = new Array(T);
    for (let t = 0; t < T; t++) a[bb][t] = new Float64Array(d);
  }
  return a;
}
function randn(r, c, s) {
  const a = zeros(r, c);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
    let u = Math.random(), v = Math.random();
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    a[i][j] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * s;
  }
  return a;
}
function matmul(A, B) {
  const r = A.length, n = B.length, c = B[0].length;
  const C = zeros(r, c);
  for (let i = 0; i < r; i++) {
    const Ai = A[i], Ci = C[i];
    for (let k = 0; k < n; k++) {
      const aik = Ai[k], Bk = B[k];
      for (let j = 0; j < c; j++) Ci[j] += aik * Bk[j];
    }
  }
  return C;
}
function matmulT(A, B) {
  const r = A.length, n = A[0].length, c = B.length;
  const C = zeros(r, c);
  for (let i = 0; i < r; i++) {
    const Ai = A[i], Ci = C[i];
    for (let k = 0; k < n; k++) {
      const aik = Ai[k];
      for (let j = 0; j < c; j++) Ci[j] += aik * B[j][k];
    }
  }
  return C;
}
function matmul3(A, B) {
  const Bn = A.length, T = A[0].length, m = B[0].length;
  const C = zeros3(Bn, T, m);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const Ai = A[bb][t], Ci = C[bb][t];
    for (let k = 0; k < B.length; k++) {
      const aik = Ai[k], Bk = B[k];
      for (let j = 0; j < m; j++) Ci[j] += aik * Bk[j];
    }
  }
  return C;
}
function matmul3T(A, B) {
  const Bn = A.length, T = A[0].length, k = A[0][0].length, m = B.length;
  const C = zeros3(Bn, T, m);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const Ai = A[bb][t], Ci = C[bb][t];
    for (let kk = 0; kk < k; kk++) {
      const aik = Ai[kk];
      for (let j = 0; j < m; j++) Ci[j] += aik * B[j][kk];
    }
  }
  return C;
}
function addMat3(A, B) {
  const Bn = A.length, T = A[0].length, d = A[0][0].length;
  const C = zeros3(Bn, T, d);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++)
    for (let i = 0; i < d; i++) C[bb][t][i] = A[bb][t][i] + B[bb][t][i];
  return C;
}
function addBias3(A, b) {
  for (let bb = 0; bb < A.length; bb++) for (let t = 0; t < A[bb].length; t++) {
    const row = A[bb][t];
    for (let j = 0; j < b.length; j++) row[j] += b[j];
  }
}
function reluInPlace3(A) {
  for (let bb = 0; bb < A.length; bb++) for (let t = 0; t < A[bb].length; t++) {
    const row = A[bb][t];
    for (let j = 0; j < row.length; j++) if (row[j] < 0) row[j] = 0;
  }
}
function outerSum(a, b) {
  const Bn = a.length, T = a[0].length, n = a[0][0].length, m = b[0][0].length;
  const C = zeros(n, m);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const ai = a[bb][t], bi = b[bb][t];
    for (let i = 0; i < n; i++) {
      const Ci = C[i], aiv = ai[i];
      for (let j = 0; j < m; j++) Ci[j] += aiv * bi[j];
    }
  }
  return C;
}
function sumOverBT(a) {
  const Bn = a.length, T = a[0].length, m = a[0][0].length;
  const C = new Float64Array(m);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const row = a[bb][t];
    for (let j = 0; j < m; j++) C[j] += row[j];
  }
  return C;
}
function layernorm(x, g, b) {
  const Bn = x.length, T = x[0].length, d = x[0][0].length;
  const y = new Array(Bn), means = zeros(Bn, T), invs = zeros(Bn, T);
  for (let bb = 0; bb < Bn; bb++) {
    y[bb] = new Array(T);
    for (let t = 0; t < T; t++) {
      const row = x[bb][t];
      let m = 0;
      for (let i = 0; i < d; i++) m += row[i];
      m /= d;
      let v = 0;
      for (let i = 0; i < d; i++) v += (row[i] - m) * (row[i] - m);
      v /= d;
      const inv = 1 / Math.sqrt(v + EPS);
      means[bb][t] = m;
      invs[bb][t] = inv;
      const yrow = new Float64Array(d);
      for (let i = 0; i < d; i++) yrow[i] = (row[i] - m) * inv * g[i] + b[i];
      y[bb][t] = yrow;
    }
  }
  return { y, means, invs };
}
function layernormBackward(dy, x, g, b, means, invs) {
  const Bn = x.length, T = x[0].length, d = x[0][0].length;
  const dx = zeros3(Bn, T, d);
  const dg = new Float64Array(d), db = new Float64Array(d);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const m = means[bb][t], inv = invs[bb][t];
    let sdy = 0, sdyx = 0;
    for (let i = 0; i < d; i++) {
      sdy += dy[bb][t][i];
      sdyx += dy[bb][t][i] * (x[bb][t][i] - m);
    }
    const dv = -0.5 * inv * inv * inv * sdyx;
    const dmu = -inv * sdy;
    for (let i = 0; i < d; i++) {
      const xhat = (x[bb][t][i] - m) * inv;
      dx[bb][t][i] = dy[bb][t][i] * g[i] * inv + dv * 2 * (x[bb][t][i] - m) / d + dmu / d;
      dg[i] += dy[bb][t][i] * xhat;
      db[i] += dy[bb][t][i];
    }
  }
  return { dx, dg, db };
}
function attentionForward(q, k, v, T) {
  const Bn = q.length, d = q[0][0].length;
  const out = zeros3(Bn, T, d);
  const probs = new Array(Bn);
  const scale = 1 / Math.sqrt(DH);
  for (let bb = 0; bb < Bn; bb++) {
    probs[bb] = new Array(H);
    for (let hd = 0; hd < H; hd++) {
      const off = hd * DH;
      const P = zeros(T, T);
      probs[bb][hd] = P;
      for (let t = 0; t < T; t++) {
        const scores = new Float64Array(t + 1);
        for (let t2 = 0; t2 <= t; t2++) {
          let s = 0;
          for (let i = 0; i < DH; i++) s += q[bb][t][off + i] * k[bb][t2][off + i];
          scores[t2] = s * scale;
        }
        let mx = -Infinity;
        for (let t2 = 0; t2 <= t; t2++) mx = Math.max(mx, scores[t2]);
        let sm = 0;
        for (let t2 = 0; t2 <= t; t2++) { scores[t2] = Math.exp(scores[t2] - mx); sm += scores[t2]; }
        for (let t2 = 0; t2 <= t; t2++) P[t][t2] = scores[t2] / sm;
        for (let j = 0; j < DH; j++) {
          let o = 0;
          for (let t2 = 0; t2 <= t; t2++) o += P[t][t2] * v[bb][t2][off + j];
          out[bb][t][off + j] += o;
        }
      }
    }
  }
  return { out, probs };
}
function attentionBackward(dout, q, k, v, probs, T) {
  const Bn = q.length, d = q[0][0].length;
  const dq = zeros3(Bn, T, d), dk = zeros3(Bn, T, d), dv = zeros3(Bn, T, d);
  const scale = 1 / Math.sqrt(DH);
  for (let bb = 0; bb < Bn; bb++) for (let hd = 0; hd < H; hd++) {
    const off = hd * DH;
    const P = probs[bb][hd];
    for (let t = 0; t < T; t++) {
      const dP = new Float64Array(t + 1);
      for (let t2 = 0; t2 <= t; t2++) {
        let s = 0;
        for (let j = 0; j < DH; j++) s += dout[bb][t][off + j] * v[bb][t2][off + j];
        dP[t2] = s;
      }
      let total = 0;
      for (let t2 = 0; t2 <= t; t2++) total += P[t][t2] * dP[t2];
      for (let t2 = 0; t2 <= t; t2++) {
        const ds = (dP[t2] - total) * P[t][t2] * scale;
        for (let i = 0; i < DH; i++) {
          dq[bb][t][off + i] += ds * k[bb][t2][off + i];
          dk[bb][t2][off + i] += ds * q[bb][t][off + i];
        }
      }
    }
    for (let t2 = 0; t2 < T; t2++) for (let t = t2; t < T; t++) {
      const w = P[t][t2];
      for (let j = 0; j < DH; j++) dv[bb][t2][off + j] += w * dout[bb][t][off + j];
    }
  }
  return { dq, dk, dv };
}
function initParams() {
  const P = {};
  P.wte = randn(V, D, 0.1);
  P.wpe = randn(TL, D, 0.02);
  P.blocks = [];
  for (let l = 0; l < L; l++) {
    P.blocks.push({
      ln1_g: Float64Array.from({ length: D }, () => 1), ln1_b: new Float64Array(D),
      wq: randn(D, D, 0.1), wk: randn(D, D, 0.1), wv: randn(D, D, 0.1), wo: randn(D, D, 0.1),
      ln2_g: Float64Array.from({ length: D }, () => 1), ln2_b: new Float64Array(D),
      w1: randn(D, 4 * D, 0.1), b1: new Float64Array(4 * D),
      w2: randn(4 * D, D, 0.1), b2: new Float64Array(D)
    });
  }
  P.lnf_g = Float64Array.from({ length: D }, () => 1);
  P.lnf_b = new Float64Array(D);
  P.wcls = randn(D, V, 0.02);
  return P;
}
function forward(P, x) {
  const Bn = x.length, T = x[0].length;
  let h = zeros3(Bn, T, D);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const src = P.wte[x[bb][t]], pe = P.wpe[t], row = h[bb][t];
    for (let i = 0; i < D; i++) row[i] = src[i] + pe[i];
  }
  const caches = [];
  for (let l = 0; l < L; l++) {
    const bl = P.blocks[l];
    const hIn = h;
    const ln1 = layernorm(h, bl.ln1_g, bl.ln1_b);
    const q = matmul3(ln1.y, bl.wq);
    const k = matmul3(ln1.y, bl.wk);
    const v = matmul3(ln1.y, bl.wv);
    const att = attentionForward(q, k, v, T);
    const ao = matmul3(att.out, bl.wo);
    const h1 = addMat3(h, ao);
    const ln2 = layernorm(h1, bl.ln2_g, bl.ln2_b);
    const f1 = matmul3(ln2.y, bl.w1);
    addBias3(f1, bl.b1);
    reluInPlace3(f1);
    const f2 = matmul3(f1, bl.w2);
    addBias3(f2, bl.b2);
    const h2 = addMat3(h1, f2);
    caches.push({ hIn, ln1, q, k, v, att, ao, h1, ln2, f1, f2, h2 });
    h = h2;
  }
  const lnf = layernorm(h, P.lnf_g, P.lnf_b);
  const logits = matmul3(lnf.y, P.wcls);
  return { logits, lnf, hIn: h, caches };
}
function backward(P, fwd, x, y) {
  const Bn = x.length, T = x[0].length;
  const logits = fwd.logits;
  const dlogits = zeros3(Bn, T, V);
  let loss = 0;
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const row = logits[bb][t], drow = dlogits[bb][t];
    let mx = -Infinity;
    for (let i = 0; i < V; i++) mx = Math.max(mx, row[i]);
    let sm = 0;
    for (let i = 0; i < V; i++) { drow[i] = Math.exp(row[i] - mx); sm += drow[i]; }
    for (let i = 0; i < V; i++) drow[i] /= sm;
    loss += -Math.log(drow[y[bb][t]] + 1e-9);
    drow[y[bb][t]] -= 1;
  }
  loss /= Bn * T;
  const sc = 1 / (Bn * T);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const drow = dlogits[bb][t];
    for (let i = 0; i < V; i++) drow[i] *= sc;
  }
  const G = {};
  const dlnfY = matmul3T(dlogits, P.wcls);
  G.wcls = outerSum(fwd.lnf.y, dlogits);
  let lng = layernormBackward(dlnfY, fwd.hIn, P.lnf_g, P.lnf_b, fwd.lnf.means, fwd.lnf.invs);
  G.lnf_g = lng.dg;
  G.lnf_b = lng.db;
  let dh = lng.dx;
  G.blocks = new Array(L);
  for (let l = L - 1; l >= 0; l--) {
    const bl = P.blocks[l], c = fwd.caches[l];
    const Gb = G.blocks[l] = {};
    const df2 = dh;
    Gb.w2 = outerSum(c.f1, df2);
    Gb.b2 = sumOverBT(df2);
    const df1 = matmul3T(df2, bl.w2);
    for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
      const f1row = c.f1[bb][t], drow = df1[bb][t];
      for (let i = 0; i < 4 * D; i++) if (f1row[i] <= 0) drow[i] = 0;
    }
    Gb.w1 = outerSum(c.ln2.y, df1);
    Gb.b1 = sumOverBT(df1);
    const dln2Y = matmul3T(df1, bl.w1);
    const lng2 = layernormBackward(dln2Y, c.h1, bl.ln2_g, bl.ln2_b, c.ln2.means, c.ln2.invs);
    Gb.ln2_g = lng2.dg;
    Gb.ln2_b = lng2.db;
    const dh1 = addMat3(lng2.dx, dh);
    Gb.wo = outerSum(c.att.out, dh1);
    const datt = matmul3T(dh1, bl.wo);
    const attB = attentionBackward(datt, c.q, c.k, c.v, c.att.probs, T);
    Gb.wq = outerSum(c.ln1.y, attB.dq);
    Gb.wk = outerSum(c.ln1.y, attB.dk);
    Gb.wv = outerSum(c.ln1.y, attB.dv);
    const dln1Y = addMat3(addMat3(matmul3T(attB.dq, bl.wq), matmul3T(attB.dk, bl.wk)), matmul3T(attB.dv, bl.wv));
    const lng1 = layernormBackward(dln1Y, c.hIn, bl.ln1_g, bl.ln1_b, c.ln1.means, c.ln1.invs);
    Gb.ln1_g = lng1.dg;
    Gb.ln1_b = lng1.db;
    // h -> h1 の残差接続: 直接経路(dh1)とLN→Attention経路(lng1.dx)の両方を足す
    dh = addMat3(lng1.dx, dh1);
  }
  G.wte = zeros(V, D);
  G.wpe = zeros(TL, D);
  for (let bb = 0; bb < Bn; bb++) for (let t = 0; t < T; t++) {
    const row = dh[bb][t];
    for (let i = 0; i < D; i++) {
      G.wte[x[bb][t]][i] += row[i];
      G.wpe[t][i] += row[i];
    }
  }
  return { G, loss };
}
function visitArray(a, fn) {
  for (let i = 0; i < a.length; i++) {
    if (typeof a[i] === "number") fn(a[i], null, i);
    else for (let j = 0; j < a[i].length; j++) fn(a[i][j], i, j);
  }
}
function visitGrads(G, fn) {
  for (const key in G) {
    if (key === "blocks") {
      for (const Gb of G.blocks) for (const k in Gb) visitArray(Gb[k], fn);
    } else visitArray(G[key], fn);
  }
}
function scaleGrads(G, s) {
  for (const key in G) {
    if (key === "blocks") {
      for (const Gb of G.blocks) for (const k in Gb) scaleArr(Gb[k], s);
    } else scaleArr(G[key], s);
  }
}
function scaleArr(a, s) {
  for (let i = 0; i < a.length; i++) {
    if (typeof a[i] === "number") a[i] *= s;
    else { const row = a[i]; for (let j = 0; j < row.length; j++) row[j] *= s; }
  }
}
function gradNorm(G) {
  let tot = 0;
  visitGrads(G, v => { tot += v * v; });
  return Math.sqrt(tot);
}
function adamUpdate(P, G, m, vv, lr, step) {
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const c1 = 1 - Math.pow(b1, step), c2 = 1 - Math.pow(b2, step);
  const pairs = [
    ["wte", P.wte, G.wte], ["wpe", P.wpe, G.wpe], ["wcls", P.wcls, G.wcls],
    ["lnf_g", P.lnf_g, G.lnf_g], ["lnf_b", P.lnf_b, G.lnf_b]
  ];
  for (let l = 0; l < L; l++) {
    const bl = P.blocks[l], Gb = G.blocks[l];
    for (const key of ["ln1_g", "ln1_b", "wq", "wk", "wv", "wo", "ln2_g", "ln2_b", "w1", "b1", "w2", "b2"]) {
      pairs.push(["b" + l + "_" + key, bl[key], Gb[key]]);
    }
  }
  for (const pair of pairs) {
    const name = pair[0], p = pair[1], g = pair[2];
    if (p.length > 0 && typeof p[0] !== "number") {
      const r = p.length, c = p[0].length;
      if (!m[name]) { m[name] = zeros(r, c); vv[name] = zeros(r, c); }
      const mm = m[name], vvv = vv[name];
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
        mm[i][j] = b1 * mm[i][j] + (1 - b1) * g[i][j];
        vvv[i][j] = b2 * vvv[i][j] + (1 - b2) * g[i][j] * g[i][j];
        p[i][j] -= lr * (mm[i][j] / c1) / (Math.sqrt(vvv[i][j] / c2) + eps);
      }
    } else {
      const n = p.length;
      if (!m[name]) { m[name] = new Float64Array(n); vv[name] = new Float64Array(n); }
      const mm = m[name], vvv = vv[name];
      for (let i = 0; i < n; i++) {
        mm[i] = b1 * mm[i] + (1 - b1) * g[i];
        vvv[i] = b2 * vvv[i] + (1 - b2) * g[i] * g[i];
        p[i] -= lr * (mm[i] / c1) / (Math.sqrt(vvv[i] / c2) + eps);
      }
    }
  }
}
function sampleBatch() {
  const x = [], y = [];
  for (let b = 0; b < BATCH; b++) {
    const s = Math.floor(Math.random() * (TRAIN_TOKENS.length - TL - 1));
    const xi = [], yi = [];
    for (let t = 0; t < TL; t++) { xi.push(TRAIN_TOKENS[s + t]); yi.push(TRAIN_TOKENS[s + t + 1]); }
    x.push(xi);
    y.push(yi);
  }
  return { x, y };
}
function generate(P, seed, n, temp) {
  const seq = seed.slice();
  while (seq.length < TL) seq.unshift(TOK[" "]);
  const out = seed.slice();
  for (let i = 0; i < n; i++) {
    const inp = seq.slice(seq.length - TL);
    const fwd = forward(P, [inp]);
    const row = fwd.logits[0][TL - 1];
    let mx = -Infinity;
    for (let j = 0; j < V; j++) mx = Math.max(mx, row[j] / temp);
    const probs = new Float64Array(V);
    let sm = 0;
    for (let j = 0; j < V; j++) { probs[j] = Math.exp(row[j] / temp - mx); sm += probs[j]; }
    let r = Math.random() * sm;
    let ch = V - 1;
    for (let j = 0; j < V; j++) { r -= probs[j]; if (r <= 0) { ch = j; break; } }
    seq.push(ch);
    out.push(ch);
  }
  return out.map(i => VOCAB[i]).join("");
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9);
}

// TileKV serving demo. The page replays recorded requests: for each featured question, the pieces of the answer that
// each server streamed and their arrival times, recorded while other users' questions arrived at the shown rate.
// English is the page's own text (index.html for static strings, I18N.en for dynamic ones); Korean replaces both.
"use strict";

const I18N = {
  en: {
    tag: "Serving demo", paper: "Paper", dark: "Dark", light: "Light",
    h1: "TileKV: Fast LLM Serving on CPUs by Rearchitecting the KV Cache",
    heroPre: "Up to", heroUnit: "×", heroPost: "the load of vLLM within the same latency targets",
    heroSmall: (x) => `${x}× the load of vLLM with FP8 KV`,
    overV: "the load of vLLM", tileSubF: (x) => `${x}× the load of vLLM with FP8 KV`,
    tileNoneBig: "vLLM stayed below 90% at every load",
    mechH: "Reading a cached document once per question",
    mechP: "A question about a cached document adds new tokens after it. vLLM computes their attention in blocks of new tokens and passes over the document's KV once for every block. TileKV passes over it once and multiplies it with all of the question's new tokens on the matrix engine.",
    mechCap: "Illustration of the passes over the KV, with four blocks of new tokens; not drawn to time.",
    mechDoc: "Document KV", mechNew: "New tokens of the question",
    mechPass1: "1 pass over the KV", mechPassN: (n) => `${n} passes over the KV`,
    footCode: "Code and full results on GitHub",
    lede: "TileKV is a KV cache for LLM serving on CPUs with matrix engines such as Intel AMX, built into vLLM. When a question arrives about a cached document, TileKV reads the document's KV once for all of the question's new tokens instead of once per block of them, keeps cached KV in a format the matrix engine multiplies directly, and forms each step so that waiting answers keep their latency targets. Pick a question to replay how three servers answered it while other users were sending questions too.",
    pickQ: "Pick a question", replay: "Replay",
    howH: "How these runs were made",
    how1: "Each recording is the measured run of the repository's results: Qwen3-8B with INT8 weights served by TileKV, by " +
      "vLLM with its 16-bit KV cache, and by vLLM with FP8 KV, on the same CPU and cores, with prefix caching on. Other " +
      "users' questions arrive at the rate shown, and the featured questions are sent in the middle of the run. A request " +
      "meets its target when its first token arrives within max(0.5 s, three times the unloaded prefill time of its " +
      "uncached tokens) and the rest of the answer takes at most 100 ms per token.",
    how2: "This page replays recorded requests. Questions and answers are shown as recorded, and answers come from the model and can be wrong. Each question's answer length is capped as in the benchmark, so some answers stop mid-sentence.",
    foot: "TileKV: Rearchitecting the KV Cache for On-CPU LLM Serving (arXiv 2612.12029).",
    tileHead: (w) => w,
    goodputUnit: "req/s", goodputNote: "Highest load at which 90% of requests meet their targets",
    sysTilekv: "TileKV", sysFp8: "vLLM, FP8 KV", sysVllm: "vLLM",
    load: (rate, n, docs, tok) => `Other users: ${rate} questions per second on ${docs} documents of ${tok} tokens`,
    docLine: (tok) => `Document (${tok} tokens), cached before the question:`,
    waiting: "Waiting for the first token", answering: "Answering",
    done: (s) => `Done after ${s}`, never: (s) => `No answer within ${s}`,
    first: (s) => `First token ${s}`, perTok: (ms) => `${ms} ms per token`, cached: (k) => `${k} tokens from the cache`,
    met: "Met its targets", missed: "Missed its targets",
    att: (p, n) => `In this run, ${p} of ${n} requests met their targets`,
    speed1: "Replaying in real time", speedN: (x) => `Fast-forwarding at ${x}×; clocks show real seconds`,
    tabs: { loogle: "Long documents", "warm-8k": "Shared documents" },
    runCap: (n, min) => `Every one of the ${n} requests in the recorded run, in order of arrival over ${min} minutes`,
    keyMet: "met its targets", keyMissed: "missed them", keyHere: "the question below",
  },
  ko: {
    tag: "서빙 데모",
    paper: "논문",
    dark: "어둡게",
    light: "밝게",
    h1: "TileKV: KV cache 재설계로 CPU 기반 LLM 서빙 가속",
    heroPre: "같은 응답 시간 목표를 지키면서 vLLM 대비 최대",
    heroUnit: "배",
    heroPost: "부하를 처리합니다",
    heroSmall: (x) => `FP8 KV를 쓰는 vLLM 대비 ${x}배 부하`,
    overV: "vLLM 대비 처리 부하",
    tileSubF: (x) => `FP8 KV를 쓰는 vLLM 대비 ${x}배 부하`,
    tileNoneBig: "vLLM은 모든 부하에서 목표 충족률 90% 미만",
    mechH: "캐시에 담긴 문서를 질문당 한 번만 읽기",
    mechP: "캐시에 담긴 문서에 질문하면 문서 뒤에 새 토큰이 붙습니다. vLLM은 새 토큰을 블록으로 나눠 어텐션을 계산하고, 블록마다 문서 KV를 한 번씩 읽습니다. TileKV는 문서 KV를 한 번만 읽고 행렬 연산 엔진에서 질문의 새 토큰 전체와 곱합니다.",
    mechCap: "새 토큰이 4개 블록일 때 문서 KV를 읽는 과정을 보여 줍니다. 그림의 길이는 실제 처리 시간과 무관합니다.",
    mechDoc: "문서 KV",
    mechNew: "질문의 새 토큰",
    mechPass1: "KV 읽기 1회",
    mechPassN: (n) => `KV 읽기 ${n}회`,
    footCode: "GitHub에서 코드와 전체 결과 보기",
    lede: "TileKV는 vLLM에 내장된 KV cache입니다. Intel AMX 같은 행렬 연산 엔진을 갖춘 CPU에서 LLM을 서빙할 때 씁니다. 캐시에 담긴 문서에 질문이 들어오면, 새 토큰 블록마다 문서 KV를 읽는 대신 한 번만 읽어 새 토큰 전체를 처리합니다. 캐시에는 행렬 연산 엔진이 바로 곱셈에 쓸 수 있는 형식으로 KV를 저장합니다. 응답을 기다리는 요청도 지연 시간 목표를 지킬 수 있도록 step마다 처리할 작업을 조정합니다. 질문을 고르면 다른 사용자들도 질문을 보내는 동안 서버 세 대가 어떻게 답했는지 다시 볼 수 있습니다.",
    pickQ: "질문 고르기",
    replay: "다시 재생",
    howH: "실험 조건과 측정 방법",
    how1: "저장소에 실린 결과를 얻은 실험의 측정 기록을 그대로 사용합니다. TileKV, 16비트 KV cache를 쓰는 vLLM, FP8 KV를 쓰는 vLLM을 비교했습니다. 세 구성 모두 같은 CPU와 코어에서 prefix caching을 켜고, INT8 가중치를 적용한 Qwen3-8B를 서빙했습니다. 다른 사용자의 질문은 화면에 표시된 속도로 들어왔고, 데모에서 고를 수 있는 질문은 실험 중간에 보냈습니다. 첫 토큰이 max(0.5 s, 캐시에 없는 토큰을 부하 없이 prefill하는 데 걸리는 시간의 3배) 안에 도착하고, 나머지 응답에 걸린 시간이 토큰당 100 ms 이하면 목표를 충족한 요청으로 집계합니다.",
    how2: "미리 기록한 요청을 재생하는 페이지입니다. 질문과 답은 기록된 영어 원문 그대로 보여 주며, 답은 모델이 생성한 것이라 틀릴 수 있습니다. 답의 길이는 벤치마크와 같은 상한으로 잘라서 문장 중간에 끝나는 답도 있습니다.",
    goodputNote: "요청의 90%가 응답 시간 목표를 충족하는 최대 부하",
    load: (rate, n, docs, tok) => `다른 사용자 질문 · ${tok}토큰 문서 ${docs}개에 초당 ${rate}개`,
    docLine: (tok) => `질문 전에 캐시한 문서 (${tok}토큰)`,
    waiting: "첫 토큰 대기 중",
    answering: "답변 중",
    done: (s) => `${s} 만에 완료`,
    never: (s) => `${s} 안에 답변 없음`,
    first: (s) => `첫 토큰까지 ${s}`,
    perTok: (ms) => `토큰당 ${ms} ms`,
    cached: (k) => `캐시에서 가져온 토큰 ${k}개`,
    met: "목표 충족",
    missed: "목표 미달",
    att: (p, n) => `이번 실험에서는 요청 ${n}개 중 ${p}가 목표를 충족했습니다.`,
    speed1: "실시간 재생 중",
    speedN: (x) => `${x}배속 재생 중 · 시계는 실제 경과 시간(초)`,
    runCap: (n, min) => `실험 중 ${min}분간 들어온 요청 ${n}개를 모두 도착 순서대로 표시합니다.`,
    keyMet: "목표 충족",
    keyMissed: "목표 미달",
    keyHere: "아래 질문",
    tileHead: (w) => w, sysTilekv: "TileKV", sysFp8: "vLLM, FP8 KV", sysVllm: "vLLM", goodputUnit: "req/s",
    foot: "TileKV: Rearchitecting the KV Cache for On-CPU LLM Serving (arXiv 2612.12029).",
    tabs: { loogle: "긴 문서", "warm-8k": "공유 문서" },
  },
};

// Goodput (req/s) from the repository's Results table (Qwen3-8B): TileKV, vLLM with FP8 KV, vLLM with 16-bit KV.
// The ratios are the table's own (computed there from unrounded goodputs).
const TILES = [
  { w: "LooGLE", t: 2.33, f: 1.25, v: 0.048, rf: "1.9", rv: "48.3" },
  { w: "Warm 8K", t: 2.39, f: 1.30, v: 0.60, rf: "1.8", rv: "4.0" },
  { w: "Warm 16K", t: 1.89, f: 0.99, v: 0.46, rf: "1.9", rv: "4.1" },
  { w: "Conversation", t: 0.026, f: 0.012, v: 0.0094, rf: "2.1", rv: "2.8" },
  { w: "Tool & agent", t: 0.075, f: 0.034, v: null, rf: "2.2", rv: null },
];
const SYSTEMS = [["tilekv", "sysTilekv"], ["vllm-fp8", "sysFp8"], ["vllm", "sysVllm"]];
const NB = " ";
const $ = (id) => document.getElementById(id);
let lang = "en", DATA = null, scen = 0, req = 0, timer = null;

function t(key, ...args) {
  const v = key in I18N[lang] ? I18N[lang][key] : I18N.en[key];
  return typeof v === "function" ? v(...args) : v;
}
const secs = (s) => (s < 10 ? s.toFixed(2) : s < 100 ? s.toFixed(1) : Math.round(s).toString()) + NB + "s";
const num = (x) => (x >= 1 ? x.toFixed(2) : x >= 0.1 ? x.toFixed(3) : x.toPrecision(2));
const fmtMult = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(1));

function setLang(l, save) {
  lang = l === "ko" ? "ko" : "en";
  if (save) {
    try {  // the URL carries the choice, so a reload keeps it and a plain link opens in English
      const u = new URL(location.href);
      if (lang === "en") u.searchParams.delete("lang"); else u.searchParams.set("lang", lang);
      history.replaceState(null, "", u);
    } catch (e) {}
  }
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $("lang").textContent = lang === "en" ? "한국어" : "English";
  setThemeLabel();
  renderHeadline();
  renderTiles();
  drawMech();
  if (DATA) renderScenario(false);
}
function setThemeLabel() {
  const dark = document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  $("theme").textContent = t(dark ? "light" : "dark");
}
function toggleTheme() {
  const dark = $("theme").textContent === t("dark");
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  try { localStorage.setItem("theme", document.documentElement.dataset.theme); } catch (e) {}
  setThemeLabel();
  drawMech();
  if (DATA) renderRun(DATA.scenarios[scen]);
}

function renderTiles() {
  const el = $("tiles");
  el.innerHTML = "";
  for (const x of TILES) {
    const d = document.createElement("div");
    d.className = "tile";
    const top = Math.max(x.t, x.f, x.v || 0);
    const bar = (cls, name, v) => `<div class="bar ${cls}"><span>${name}</span><i style="width:${Math.max(2, (v || 0) / top * 100)}%"></i>` +
      `<span>${v ? num(v) : "–"}</span></div>`;
    const big = x.rv ? `<div class="mult">${fmtTile(x.rv)}${t("heroUnit")}</div><div class="vs">${t("overV")}</div>`
      : `<div class="mult none">${t("tileNoneBig")}</div>`;
    d.innerHTML = `<div class="wl">${t("tileHead", x.w)}</div>${big}` +
      `<div class="fp8">${t("tileSubF", x.rf)}</div>` +
      `<div class="bars">${bar("ours", "TileKV", x.t)}${bar("", "16-bit KV", x.v)}${bar("", "FP8 KV", x.f)}</div>`;
    d.title = t("goodputNote");
    el.appendChild(d);
  }
}

// The headline: the largest ratio over vLLM (its default 16-bit KV) among the tiles, and that workload's ratio over FP8.
function renderHeadline() {
  const top = TILES.filter((x) => x.rv).reduce((a, b) => (parseFloat(b.rv) > parseFloat(a.rv) ? b : a));
  $("headline").innerHTML = `<p class="big">${[t("heroPre"), fmtTile(top.rv) + t("heroUnit"), t("heroPost")].filter(Boolean).join(" ")}</p>` +
    `<p class="small">${t("heroSmall", top.rf)}</p>`;
}
const fmtTile = (r) => { const x = parseFloat(r); return x >= 10 ? Math.round(x).toString() : r; };

// The mechanism: vLLM passes over the document's KV once per block of new tokens, TileKV once for all of them.
let mechTimer = null;
function drawMech() {
  const c = $("mech");
  if (!c) return;
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = 180;
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const g = c.getContext("2d");
  const ink = css("--ink"), muted = css("--muted"), rule = css("--rule-strong"), soft = css("--soft"), acc = css("--accent"),
    bar = css("--bar"), font = css("--sans");
  const B = 4, lanes = [["vLLM", false], ["TileKV", true]];
  const nameW = Math.min(72, w * 0.16), gap = 10, blocksW = Math.min(150, w * 0.26);
  const docX = nameW, docW = w - nameW - blocksW - gap * 2, blkX = docX + docW + gap * 2;
  const laneH = 54, top0 = 20;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cycle = 6.0;   // seconds: vLLM's four passes; TileKV's single pass takes the time of one of them, then rests
  const t0 = performance.now();
  const frame = () => {
    const tt = reduce ? cycle * 0.999 : ((performance.now() - t0) / 1000) % (cycle + 1.2);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.font = `12px ${font}`; g.textBaseline = "middle";
    g.fillStyle = muted; g.textAlign = "left";
    g.fillText(t("mechDoc"), docX, 8); g.fillText(t("mechNew"), blkX, 8);
    lanes.forEach(([name, ours], li) => {
      const y = top0 + li * (laneH + 26);
      const passT = cycle / B;
      const passes = ours ? Math.min(1, Math.floor(tt / passT) + (tt < passT ? 1 : 0)) : Math.min(B, Math.floor(tt / passT) + 1);
      const doneAll = ours ? tt >= passT : tt >= cycle;
      const k = ours ? 0 : Math.min(B - 1, Math.floor(tt / passT));   // the block being computed
      const f = doneAll ? 1 : (tt % passT) / passT;                     // progress of the current pass
      g.fillStyle = ours ? acc : ink; g.font = `${ours ? 600 : 500} 13px ${font}`;
      g.fillText(name, 0, y + laneH / 2);
      // document KV: tiles, with the part passed over in this pass shaded
      g.fillStyle = soft; g.fillRect(docX, y, docW, laneH);
      const tiles = 16;
      for (let i = 0; i < tiles; i++) {
        const x0 = docX + (docW * i) / tiles;
        const read = !doneAll && (i + 1) / tiles <= f + 1e-9;
        g.fillStyle = read ? (ours ? acc : bar) : soft;
        g.globalAlpha = read ? (ours ? 0.55 : 0.9) : 1;
        g.fillRect(x0 + 1, y + 1, docW / tiles - 2, laneH - 2);
        g.globalAlpha = 1;
      }
      g.strokeStyle = rule; g.lineWidth = 1; g.strokeRect(docX + 0.5, y + 0.5, docW - 1, laneH - 1);
      // blocks of new tokens: filled as they are computed
      const bh = (laneH - (B - 1) * 4) / B;
      for (let b = 0; b < B; b++) {
        const by = y + b * (bh + 4);
        const frac = ours ? (doneAll ? 1 : f) : (b < k || doneAll ? 1 : b === k ? f : 0);
        g.fillStyle = soft; g.fillRect(blkX, by, blocksW, bh);
        g.fillStyle = ours ? acc : bar; g.fillRect(blkX, by, blocksW * frac, bh);
        g.strokeStyle = rule; g.strokeRect(blkX + 0.5, by + 0.5, blocksW - 1, bh - 1);
      }
      // pass counter
      g.fillStyle = ours ? acc : muted; g.font = `12px ${font}`; g.textAlign = "right";
      g.fillText((ours ? 1 : passes) === 1 ? t("mechPass1") : t("mechPassN", passes), docX + docW, y + laneH + 10);
      g.textAlign = "left";
    });
    if (!reduce) mechTimer = requestAnimationFrame(frame);
  };
  if (mechTimer) cancelAnimationFrame(mechTimer);
  frame();
}

function renderScenario(resetReq = true) {
  const S = DATA.scenarios[scen];
  const tabs = $("tabs");
  tabs.innerHTML = "";
  DATA.scenarios.forEach((s, i) => {
    const b = document.createElement("button");
    b.className = "tab"; b.type = "button"; b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", i === scen ? "true" : "false");
    b.textContent = t("tabs")[s.id] || s.id;
    b.onclick = () => { scen = i; req = 0; renderScenario(); };
    tabs.appendChild(b);
  });
  $("load").textContent = t("load", S.rate, S.requests_total, S.docs, S.doc_tokens.toLocaleString("en-US"));
  renderRun(S);
  if (resetReq) req = Math.min(req, S.featured.length - 1);
  const chips = $("chips");
  chips.innerHTML = "";
  S.featured.forEach((f, i) => {
    const b = document.createElement("button");
    b.className = "chip"; b.type = "button";
    b.setAttribute("aria-pressed", i === req ? "true" : "false");
    b.textContent = f.question.replace(/^Question:\s*/, "");
    b.onclick = () => { req = i; renderScenario(false); };
    chips.appendChild(b);
  });
  start();
}

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function renderRun(S) {
  const el = $("run");
  const tmax = Math.max(...Object.values(S.timeline).flat().map((x) => x[0]), 1);
  const n = Math.max(...Object.values(S.timeline).map((v) => v.length));
  el.innerHTML = `<div class="run-cap">${t("runCap", n.toLocaleString("en-US"), Math.round(tmax / 60))}</div>`;
  for (const [sys, key] of SYSTEMS) {
    const tl = S.timeline[sys];
    if (!tl) continue;
    const row = document.createElement("div");
    row.className = "run-row" + (sys === "tilekv" ? " ours" : "");
    const met = tl.filter((x) => x[1]).length;
    row.innerHTML = `<span class="nm">${t(key)}</span><canvas data-sys="${sys}"></canvas>` +
      `<span class="pct">${Math.round(met / tl.length * 100)}%</span>`;
    el.appendChild(row);
  }
  el.insertAdjacentHTML("beforeend", `<div class="run-key"><span><i style="background:var(--ok)"></i>${t("keyMet")}</span>` +
    `<span><i style="background:var(--bad)"></i>${t("keyMissed")}</span><span><i style="background:var(--ink)"></i>${t("keyHere")}</span></div>`);
  drawRun(S, tmax);
}

function drawRun(S, tmax) {
  const F = S.featured[req];
  document.querySelectorAll("#run canvas").forEach((c) => {
    const tl = S.timeline[c.dataset.sys], dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    const g = c.getContext("2d");
    g.scale(dpr, dpr);
    const ok = css("--ok"), bad = css("--bad");
    for (const [ts, m] of tl) {
      g.fillStyle = m ? ok : bad;
      g.globalAlpha = 0.85;
      g.fillRect(ts / tmax * (w - 2), 2, Math.max(1, w / tl.length * 0.9), h - 4);
    }
    if (F && F.at_s != null) {
      g.globalAlpha = 1; g.fillStyle = css("--ink");
      g.fillRect(F.at_s / tmax * (w - 2) - 1, 0, 3, h);
    }
  });
}

function start() {
  const S = DATA.scenarios[scen], F = S.featured[req];
  [...$("chips").children].forEach((c, i) => c.setAttribute("aria-pressed", i === req ? "true" : "false"));
  drawRun(S, Math.max(...Object.values(S.timeline).flat().map((x) => x[0]), 1));
  $("doc").innerHTML = `${t("docLine", (F.prompt_tokens || S.doc_tokens).toLocaleString("en-US"))} <b>${escapeHtml(F.doc_head)}…</b>`;
  const lanes = $("lanes");
  lanes.innerHTML = "";
  const ends = [];
  for (const [sys, key] of SYSTEMS) {
    const r = F.runs[sys];
    const end = r ? (r.first_s == null ? r.cap_s : r.end_s) : 0;
    ends.push(end);
    const L = document.createElement("div");
    L.className = "lane" + (sys === "tilekv" ? " ours" : "");
    L.innerHTML = `<div class="lane-head"><span class="lane-name">${t(key)}</span><span class="lane-clock">0.00${NB}s</span></div>` +
      `<div class="progress"><i></i></div><div class="status"></div><div class="answer"></div><div class="facts"></div>` +
      `<div class="att"></div>`;
    const a = S.attainment[sys];
    const nAll = (S.timeline[sys] || []).length || a.requests;
    if (a) L.querySelector(".att").textContent = t("att", (a.attainment < 0.01 && a.attainment > 0 ? "<1" : Math.round(a.attainment * 100)) + "%", nAll.toLocaleString("en-US"));
    lanes.appendChild(L);
  }
  const maxEnd = Math.max(...ends, 0.1);
  // Real time until the TileKV and FP8 lanes are done (plus a moment), then the rest fast-forwarded in about 8 s.
  const near = Math.max(0.1, ...SYSTEMS.filter(([s]) => s !== "vllm").map(([s], k) => ends[SYSTEMS.findIndex(([x]) => x === s)]));
  const split = Math.min(maxEnd, near + 0.6);
  const fast = maxEnd - split > 1 ? Math.max(4, (maxEnd - split) / 8) : 1;
  const realAt = (w) => (w <= split ? w : split + (w - split) * fast);
  const setSpeed = (now) => { $("speed").textContent = now <= split || fast === 1 ? t("speed1") : t("speedN", Math.round(fast)); };
  if (timer) cancelAnimationFrame(timer);
  const t0 = performance.now();
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const tick = () => {
    const now = reduce ? maxEnd : Math.min(maxEnd, realAt((performance.now() - t0) / 1000));
    setSpeed(now);
    SYSTEMS.forEach(([sys], k) => drawLane(lanes.children[k], F.runs[sys], now, maxEnd, F.limit_s));
    if (now < maxEnd) timer = requestAnimationFrame(tick);
  };
  tick();
}

function drawLane(L, r, now, maxEnd, limit) {
  if (!r) { L.querySelector(".status").textContent = "–"; return; }
  const answered = r.first_s != null;
  const end = answered ? r.end_s : r.cap_s;
  const tt = Math.min(now, end);
  L.querySelector(".lane-clock").textContent = secs(tt);
  L.querySelector(".progress i").style.width = (Math.min(1, tt / maxEnd) * 100).toFixed(1) + "%";
  const st = L.querySelector(".status"), ans = L.querySelector(".answer"), facts = L.querySelector(".facts");
  if (!answered) {
    st.textContent = now < end ? t("waiting") : t("never", secs(end));
    if (now >= end) facts.innerHTML = `<span class="verdict bad">${t("missed")}</span>`;
    return;
  }
  let text = "";
  for (const [ts, piece] of r.pieces) { if (ts <= now) text += piece; else break; }
  if (now >= r.end_s && r.max_tokens && r.completion_tokens >= r.max_tokens) text += "…";   // cut at the request's max_tokens
  ans.textContent = text;
  if (now < r.first_s) st.textContent = t("waiting");
  else if (now < r.end_s) st.textContent = t("answering");
  else {
    st.textContent = t("done", secs(r.end_s));
    const n = Math.max(1, (r.completion_tokens || r.pieces.length) - 1);
    const tpot = (r.end_s - r.first_s) / n * 1000;
    const ok = r.first_s <= limit && tpot <= 100;
    facts.innerHTML = `<span>${t("first", secs(r.first_s))}</span><span>${t("perTok", Math.round(tpot))}</span>` +
      (r.cached_tokens != null ? `<span>${t("cached", r.cached_tokens.toLocaleString("en-US"))}</span>` : "") +
      `<span class="verdict ${ok ? "ok" : "bad"}">${t(ok ? "met" : "missed")}</span>`;
  }
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

async function init() {
  const inline = document.getElementById("demo-data");
  DATA = inline ? JSON.parse(inline.textContent) : await (await fetch("replay.json")).json();
  let l = "en";
  try { l = new URLSearchParams(location.search).get("lang") || "en"; } catch (e) {}
  $("lang").onclick = () => setLang(lang === "en" ? "ko" : "en", true);
  $("theme").onclick = toggleTheme;
  $("replay").onclick = start;
  window.addEventListener("resize", () => { drawMech(); if (DATA) renderRun(DATA.scenarios[scen]); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawMech(); if (DATA) renderRun(DATA.scenarios[scen]); });
  setLang(l);
}
init();

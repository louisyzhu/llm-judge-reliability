(() => {
'use strict';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const RAMP = ['7C86FF', '3FA9D9', '35C2A0', 'B4D455', 'FFD23F'].map(h => [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)));
const ramp = (x, a = 1) => {
  x = Math.max(0, Math.min(.9999, x)) * 4;
  const i = x | 0, f = x - i, c = RAMP[i].map((v, k) => Math.round(v + (RAMP[i + 1][k] - v) * f));
  return `rgba(${c},${a})`;
};
const OFF = '#1B2128', RED = '#FF5140', K = 10;
const fmt = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? '\u2212' : '') + s; };

// KR-20 on a 0/1 matrix stored row by row, with the sample variance of the totals as in the paper
function kr20(m, n) {
  const p = new Float64Array(K); let sum = 0, sq = 0;
  for (let i = 0; i < n; i++) { let t = 0; for (let j = 0; j < K; j++) { const v = m[i * K + j]; t += v; p[j] += v; } sum += t; sq += t * t; }
  const variance = (sq - sum * sum / n) / (n - 1); let pq = 0;
  for (let j = 0; j < K; j++) { const q = p[j] / n; pq += q * (1 - q); }
  return variance > 0 ? K / (K - 1) * (1 - pq / variance) : 0;
}

/* ---------- the dial ---------- */
let dials = 0;
function dial(host, digits) {
  const id = 'g' + dials++, L = Math.PI * 100;
  let arcs = '';
  for (let i = 0; i < 60; i++) {
    const a0 = Math.PI * (1 + i / 60), a1 = Math.PI * (1 + (i + 1.12) / 60);
    const pt = a => `${(130 + 100 * Math.cos(a)).toFixed(2)} ${(124 + 100 * Math.sin(a)).toFixed(2)}`;
    arcs += `<path d="M${pt(a0)}A100 100 0 0 1 ${pt(Math.min(a1, 2 * Math.PI))}" stroke="${ramp((i + .5) / 60)}"/>`;
  }
  const half = 'M30 124A100 100 0 0 1 230 124';
  host.innerHTML = `<svg class="dial" viewBox="0 0 260 142" role="img" aria-label=""><mask id="${id}"><path d="${half}" fill="none" stroke="#fff" stroke-width="24" stroke-linecap="round" stroke-dasharray="0 999"/></mask>
    <path d="${half}" fill="none" stroke="#262E37" stroke-width="24" stroke-linecap="round"/><g fill="none" stroke-width="26" mask="url(#${id})">${arcs}<circle cx="30" cy="124" r="13" fill="${ramp(0)}" stroke="none"/><circle cx="230" cy="124" r="13" fill="${ramp(1)}" stroke="none"/></g>
    <text x="130" y="126" text-anchor="middle" font-size="60"></text></svg>`;
  const svg = host.firstChild, bar = svg.querySelector('mask path'), txt = svg.querySelector('text');
  let now = null;
  return v => {
    now = v;
    bar.setAttribute('stroke-dasharray', `${Math.max(0.01, L * Math.min(1, v))} 999`);
    bar.style.opacity = v > .001 ? 1 : 0;
    txt.textContent = fmt(v, digits);
    txt.style.fontSize = digits > 2 ? '56px' : '64px';
    svg.setAttribute('aria-label', 'Reliability score ' + fmt(v, digits));
  };
}
function glide(from, to, ms, step, end) {
  if (still || from === to) { step(to); end && end(); return; }
  const t0 = performance.now();
  (function f(t) { const u = Math.min(1, (t - t0) / ms), e = 1 - (1 - u) ** 3; step(from + (to - from) * e); u < 1 ? requestAnimationFrame(f) : end && end(); })(t0);
}
function fit(cv, h) {
  const w = cv.clientWidth, r = Math.min(3, devicePixelRatio || 1);
  cv.width = Math.round(w * r); cv.height = Math.round(h * r); cv.style.height = h + 'px';
  const c = cv.getContext('2d'); c.setTransform(r, 0, 0, r, 0, 0); return [c, w];
}
function tile(c, x, y, w, h, r, fill) { c.beginPath(); c.roundRect ? c.roundRect(x, y, w, h, r) : c.rect(x, y, w, h); c.fillStyle = fill; c.fill(); }

/* ---------- 1,800 real verdicts ---------- */
const { questions, rows } = window.BANK, N = rows.length;
const gold = new Uint8Array(N * K), judge = new Uint8Array(N * K), wrong = [];
rows.forEach((r, i) => { for (let j = 0; j < K; j++) { gold[i * K + j] = +r[2][j]; judge[i * K + j] = +r[3][j]; if (r[2][j] !== r[3][j]) wrong.push(i * K + j); } });
const total = rows.map(r => [...r[2]].reduce((a, b) => a + +b, 0));
// The same numbers of false accepts and false rejects at random places. The paper reports a mean of 0.470 over such draws,
// and SCATTER is a draw picked because its value equals that mean.
const scattered = new Uint8Array(gold), stray = [];
{
  let q = window.BANK.scatter >>> 0; const r = () => { q = (q + 0x6D2B79F5) | 0; let t = Math.imul(q ^ q >>> 15, 1 | q); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  for (const bit of [0, 1]) {
    const pool = []; for (let k = 0; k < N * K; k++) if (gold[k] === bit) pool.push(k);
    for (let n = wrong.filter(k => gold[k] === bit).length; n > 0; n--) { const k = pool.splice(r() * pool.length | 0, 1)[0]; scattered[k] = 1 - bit; stray.push(k); }
  }
}
const SET = { judge, gold, scattered }, MISS = { judge: wrong, gold: [], scattered: stray };
const SCORE = { judge: kr20(judge, N), gold: kr20(gold, N), scattered: kr20(scattered, N) };
window.__score = SCORE;
const setA = dial($('#dialA'), 3);
let shown = 'judge', before = 'judge', move = 1, picked = -1, geo = null; // the picture passes from one set of verdicts to the next, from left to right

function drawBank() {
  const cv = $('#mosaic'), w0 = cv.clientWidth, bands = w0 > 900 ? 2 : w0 > 520 ? 3 : 5, cols = Math.ceil(N / bands);
  const pitch = w0 / cols, size = pitch * .8, gap = pitch * 1.7, H = bands * K * pitch + (bands - 1) * gap;
  const [c] = fit(cv, H); geo = { bands, cols, pitch, gap };
  c.clearRect(0, 0, w0, H);
  const one = (x, y, k, set, hue, alpha, grow) => {
    const g = gold[k], v = SET[set][k]; c.globalAlpha = alpha;
    if (g === v) { if (v) tile(c, x, y, size, size, size * .22, ramp(hue)); }
    else {
      const s = size * grow; tile(c, x + (size - s) / 2, y + (size - s) / 2, s, s, s * .22, RED);
      if (!v) { c.fillStyle = '#101418'; const q = size * .42; c.fillRect(x + (size - q) / 2, y + (size - q) / 2, q, q); }
    }
    c.globalAlpha = 1;
  };
  for (let i = 0; i < N; i++) {
    const b = i / cols | 0, x = (i % cols) * pitch, y0 = b * (K * pitch + gap), hue = (total[i] / K - .05) / .9;
    const u = Math.max(0, Math.min(1, move * 1.5 - (i % cols) / cols * .5)), grow = 1 + .55 * Math.sin(Math.PI * u);
    for (let j = 0; j < K; j++) {
      const k = i * K + j, y = y0 + j * pitch;
      tile(c, x, y, size, size, size * .22, OFF);
      if (SET[before][k] === SET[shown][k]) one(x, y, k, shown, hue, 1, 1);
      else { if (u < 1) one(x, y, k, before, hue, 1 - u, grow); if (u > 0) one(x, y, k, shown, hue, u, grow); }
    }
  }
  if (picked >= 0) {
    const i = picked / K | 0, j = picked % K, x = (i % cols) * pitch, y = (i / cols | 0) * (K * pitch + gap) + j * pitch, m = Math.max(3, pitch * .3);
    c.strokeStyle = '#F4F5F2'; c.lineWidth = 2.5; c.beginPath(); c.roundRect ? c.roundRect(x - m, y - m, size + 2 * m, size + 2 * m, 5) : c.rect(x - m, y - m, size + 2 * m, size + 2 * m); c.stroke();
  }
}
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
function tell(k) {
  picked = k; drawBank();
  if (k < 0) return;
  const i = k / K | 0, j = k % K, q = questions[rows[i][1]], g = gold[k], v = SET[shown][k];
  const truth = g ? 'The answer does say this' : 'The answer never says this', mark = v ? 'present' : 'absent';
  const verdict = { judge: `, and the judge marked it ${mark}`, gold: '', scattered: `, and this tile reads ${mark}` }[shown];
  const end = g === v ? '' : shown === 'judge' ? ' <b class="red">That is a mistake.</b>' : ' <b class="red">That is a scattered mistake.</b>';
  $('#tip').innerHTML = `<b>${esc(q[0])}</b> Checklist point ${j + 1}: ${esc(q[j + 1])}. ${truth}${verdict}.${end}`;
}
const look = e => {
  if (!geo) return;
  const b = e.currentTarget.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top, bh = K * geo.pitch + geo.gap;
  const band = y / bh | 0, j = (y - band * bh) / geo.pitch | 0, i = band * geo.cols + (x / geo.pitch | 0);
  const k = j < K && i < N && x >= 0 ? i * K + j : -1;
  if (k >= 0 && k !== picked) tell(k);
};
$('#mosaic').addEventListener('pointermove', e => e.pointerType === 'touch' || look(e));
$('#mosaic').addEventListener('click', look);
let turn = 0;
$('#mistake').addEventListener('click', () => {
  if (shown === 'gold') choose('judge');
  // walk through the mistakes in an order that jumps across questions
  const list = MISS[shown]; tell(list[(turn++ * 37 + 11) % list.length]);
});
const SAY = {
  judge: 'The verdicts as the judge gave them.',
  gold: 'All 85 mistakes are gone and the statistic has barely moved. The 95% interval for the difference runs from \u22120.073 to 0.074.',
  scattered: 'As many mistakes, placed at random. The statistic falls, because this judge\u2019s own mistakes bunch within answers and that lifts it.'
};
function choose(which) {
  if (which === shown) return;
  $$('.switch button').forEach(b => b.setAttribute('aria-pressed', b.dataset.set === which));
  const a = SCORE[shown], z = SCORE[which];
  before = shown; shown = which; picked = -1;
  glide(0, 1, 1100, u => { move = u; setA(a + (z - a) * u); drawBank(); });
  $('#bankline').textContent = SAY[which];
  $('#tip').textContent = which === 'gold' ? 'Every tile now shows what the answer contains.' : 'Point at a tile, or tap one, to see the verdict behind it.';
}
$$('.switch button').forEach(b => { b.querySelector('span').textContent = fmt(SCORE[b.dataset.set], 3); b.addEventListener('click', () => choose(b.dataset.set)); });
setA(SCORE.judge);

/* ---------- the live rig: Appendix A.4 of the paper ---------- */
let seed = 20260930;
const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
// Presence rates are uniform over a width `spread` around one half and the judge flips a verdict with chance `err`.
// Two verdicts on one answer then correlate at rho, and KR-20 on a large bank is the standardised form of Section 3.
function expected(spread, err) {
  const rho = spread * spread / 12 * (1 - 2 * err) ** 2 / .25;
  return K * rho / (1 + (K - 1) * rho);
}
window.__expected = expected;
const SHOW = 24, v0 = [], e0 = [];
for (let i = 0; i < SHOW * K; i++) { v0.push(rnd()); e0.push(rnd()); }
const setB = dial($('#dialB'), 2), spread = $('#spread'), error = $('#error');
function rig() {
  const s = +spread.value, e = +error.value, score = expected(s, e), narrow = innerWidth <= 560;
  const rowH = narrow ? 13 : 16;
  if (!narrow) {
    const [b, w] = fit($('#bars'), SHOW * rowH);
    for (let i = 0; i < SHOW; i++) { const q = .5 + (.5 - (i + .5) / SHOW) * s; tile(b, 0, i * rowH, w, rowH * .76, 4, OFF); tile(b, 0, i * rowH, w * q, rowH * .76, 4, ramp((q - .1) / .8)); }
  }
  const [c, w] = fit($('#tiles'), SHOW * rowH), px = w / K;
  for (let i = 0; i < SHOW; i++) {
    const q = .5 + (.5 - (i + .5) / SHOW) * s, col = ramp((q - .1) / .8);
    for (let j = 0; j < K; j++) {
      const k = i * K + j, g = v0[k] < q, bad = e0[k] < e, x = j * px, y = i * rowH, tw = px * .84, th = rowH * .76;
      tile(c, x, y, tw, th, 4, bad && !g ? RED : g && !bad ? col : OFF);
      if (bad && g) tile(c, x + tw / 2 - 3, y + th / 2 - 3, 6, 6, 2, RED);
    }
  }
  setB(score);
  const right = Math.round(1000 * (1 - e)) / 10;
  $('#right').textContent = (right % 1 ? right.toFixed(1) : right) + '%';
  $('#ring').classList.toggle('flawless', e === 0);
  spread.setAttribute('aria-valuetext', `spread ${s.toFixed(2)}`); error.setAttribute('aria-valuetext', `${(100 * e).toFixed(1)} percent of verdicts`);
  const wrongPct = (100 * e).toFixed(e * 100 % 1 ? 1 : 0), sc = fmt(score);
  $('#benchline').textContent =
    e === 0 && score < .15 ? `The judge is perfect and scores ${sc}. Only the answers changed.` :
    e === 0 ? `The judge is perfect and scores ${sc}. Now make the answers alike.` :
    e >= .15 && score > .35 ? `Wrong on ${wrongPct}% of verdicts, and the score still reads ${sc}.` :
    score < .1 ? `The score has collapsed to ${sc}, and the judge is still right on ${(100 - wrongPct).toFixed(wrongPct % 1 ? 1 : 0)}% of verdicts.` :
    `Right on ${(100 - wrongPct).toFixed(wrongPct % 1 ? 1 : 0)}% of verdicts, with a score of ${sc}.`;
  $('#perfect').disabled = e === 0; $('#perfect').style.visibility = e === 0 ? 'hidden' : '';
}
let queued = 0; const later = () => { if (!queued) queued = requestAnimationFrame(() => { queued = 0; rig(); }); };
spread.addEventListener('input', later); error.addEventListener('input', later);
$('#perfect').addEventListener('click', () => { const a = +error.value; glide(a, 0, 700, v => { error.value = v; rig(); }, () => { error.value = 0; rig(); error.focus({ preventScroll: true }); }); });

/* ---------- pass marks: Section 4 and Table A.6 ---------- */
const CUT = { 4: { acc: [.961, 1], phi: [.741, .676], ll: [.882, .846] }, 5: { acc: [.928, 1], phi: [.600, .543], ll: [.812, .781] },
              6: { acc: [.900, 1], phi: [.516, .541], ll: [.759, .750] }, 7: { acc: [.917, 1], phi: [.608, .673], ll: [.750, .769] } };
const meters = {};
for (const m of ['acc', 'phi', 'll']) ['j', 'g'].forEach((who, w) => {
  const host = $(`#m-${m}-${who}`);
  host.innerHTML = `<div class="meter"><div class="cells" aria-hidden="true">${Array.from({ length: 20 }, (_, i) => `<i><u style="background:${m === 'acc' ? '#F4F5F2' : ramp((i + .5) / 20)}"></u></i>`).join('')}</div><output></output></div>`;
  meters[m + w] = v => { host.querySelectorAll('u').forEach((u, i) => u.style.transform = `scaleX(${Math.max(0, Math.min(1, v * 20 - i))})`); host.querySelector('output').textContent = v.toFixed(2); };
});
function cut(c) {
  const d = CUT[c]; for (const m in d) d[m].forEach((v, w) => meters[m + w](v));
  $('#cutline').textContent = `At a pass mark of ${c}, the error-free marker decides correctly every time. The dependability index gives it ${d.phi[1].toFixed(2)} and Livingston\u2013Lewis gives it ${d.ll[1].toFixed(2)}.` +
    (d.phi[1] < d.phi[0] && d.ll[1] < d.ll[0] ? ' Both values sit below the ones the judge receives.' : '');
}
$$('input[name=cut]').forEach(r => r.addEventListener('change', () => cut(r.value))); cut(5);

/* ---------- question first: Table 1 ---------- */
const ANSWERS = [
  ['Accuracy against gold, with intervals clustered on question', 'Gold labels', 'The dependability index or Livingston\u2013Lewis accuracy'],
  ['False-accept and false-reject rates for each checklist line', 'Gold labels', 'One reliability coefficient for the whole rubric'],
  ['Phrasing variance components, from a study that varies the wording', 'Several wordings of the instruction', 'Agreement across repeated runs of a single prompt'],
  ['<span class="nb">KR-20</span>', 'Neither labels nor wordings', '<span class="nb">KR-20</span> read as a property of the judge'],
  ['Livingston\u2013Lewis consistency and accuracy', 'Neither labels nor wordings', 'Accuracy against gold, which holds the checklist fixed'],
];
const tabs = $$('.qs button');
function ask(i, focus) {
  tabs.forEach((b, k) => { b.setAttribute('aria-selected', k === i); b.tabIndex = k === i ? 0 : -1; });
  const [a, b, c] = ANSWERS[i];
  $('#ans').setAttribute('aria-labelledby', 'q' + i);
  $('#ans').innerHTML = `<dl><div><dt>Report</dt><dd>${a}</dd></div><div><dt>You need</dt><dd>${b}</dd></div><div><dt>Easily confused with</dt><dd>${c}</dd></div></dl>`;
  if (focus) tabs[i].focus();
}
tabs.forEach((b, i) => { b.addEventListener('click', () => ask(i)); b.addEventListener('keydown', e => { const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (d) { e.preventDefault(); ask((i + d + tabs.length) % tabs.length, true); } }); });
ask(0);

/* ---------- small things ---------- */
$$('.copy').forEach(b => { const was = b.textContent; b.addEventListener('click', async () => { try { await navigator.clipboard.writeText($('#' + b.dataset.copy).textContent); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($('#' + b.dataset.copy)); b.textContent = 'Selected, now press copy'; } setTimeout(() => b.textContent = was, 1800); }); });
$$('.play').forEach(b => {
  const v = $('#' + b.dataset.for), say = () => b.textContent = v.paused ? 'Play' : 'Pause'; let mine = false;
  b.addEventListener('click', () => { mine = !v.paused; v.paused ? v.play() : v.pause(); });
  v.addEventListener('play', say); v.addEventListener('pause', say);
  if (still) { v.removeAttribute('autoplay'); v.pause(); mine = true; say(); }
  else if ('IntersectionObserver' in window) new IntersectionObserver(([e]) => { if (e.isIntersecting) { if (!mine) v.play().catch(() => {}); } else v.pause(); }, { threshold: .15 }).observe(v);
});
$$('.full').forEach(b => b.addEventListener('click', () => { const v = $('#' + b.dataset.for); (v.requestFullscreen || v.webkitEnterFullscreen || (() => {})).call(v); }));
const all = () => { drawBank(); rig(); };
all(); let w = innerWidth; addEventListener('resize', () => { if (innerWidth !== w) { w = innerWidth; all(); } });
})();

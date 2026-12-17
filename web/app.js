// Hold Picker: open a wall photo, click each hold on the climb; the server outlines it
// automatically (Segment Anything). Each hold: {x, y, role, polygon: [[x, y], ...]}
// in photo pixel coordinates, where (x, y) is the point that was clicked.
// Roles: "start", "finish", or "hold" (any other hold on the route: usable as a hand or
// a foot). Auto-select detects the start and finish; the user can change them.
"use strict";

const ROLE_KEYS = ["hold", "start", "finish"];
const $ = (sel) => document.querySelector(sel);

const state = {
  photo: null,        // {id, width, height, url}
  img: null,          // HTMLImageElement
  ready: null,        // Promise: photo encoded for outlining
  holds: [],
  selected: -1,
  role: "hold",
  pending: [],        // clicks waiting for an outline: [{x, y}]
  view: { s: 1, tx: 0, ty: 0 },   // screen = image * s + t   (CSS pixels)
  history: [],
  saveTimer: null,
  notice: false,      // true while an auto-select message should stay on screen
  rejected: [],       // outlines of auto-selected holds the user deleted (other routes)
  showHolds: true,    // false = photo only (outlines hidden, clicks don't edit)
};
// Outline alternatives per hold (not saved; refetched when needed). Keyed by hold object.
const alternatives = new WeakMap();

// ---------------------------------------------------------------- helpers
function roleColor(role, alpha = 1) {
  const hex = getComputedStyle(document.documentElement).getPropertyValue(`--${role || "hold"}`).trim();
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}
function toImage(sx, sy) {
  const { s, tx, ty } = state.view;
  return { x: (sx - tx) / s, y: (sy - ty) / s };
}
function stagePoint(e) {
  const r = canvas.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}
function insidePhoto(p) {
  return p.x >= 0 && p.y >= 0 && p.x <= state.photo.width && p.y <= state.photo.height;
}
function polygonArea(poly) {
  let a = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) a += (poly[j][0] + poly[i][0]) * (poly[j][1] - poly[i][1]);
  return Math.abs(a / 2);
}
function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function snapshot() {
  return JSON.stringify(state.holds.map(({ x, y, role, polygon, auto = false, guessed = false }) =>
    ({ x, y, role, polygon, auto, guessed })));
}
function pushHistory() {
  state.history.push({ holds: snapshot(), rejected: state.rejected.length });
  if (state.history.length > 200) state.history.shift();
}
function setStatus(el, text, isError = false) {
  el.textContent = text;
  el.classList.toggle("error", isError);
}
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}
const postJSON = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---------------------------------------------------------------- home screen
async function showHome() {
  state.photo = null;
  $("#editor").hidden = true;
  $("#home").hidden = false;
  if (location.hash) history.replaceState(null, "", location.pathname);

  const recent = $("#recent");
  try {
    const photos = await api("/api/photos");
    recent.replaceChildren(...photos.map((p) =>
      card(p.thumb, p.name || `${p.holds} hold${p.holds === 1 ? "" : "s"} marked`, () => openPhoto(p.id))));
    if (!photos.length) recent.innerHTML = '<p class="empty">Nothing yet.</p>';
  } catch (e) {
    recent.innerHTML = `<p class="empty">Couldn't load photos: ${e.message}</p>`;
  }

  const samples = $("#samples");
  if (!samples.childElementCount) {
    try {
      const list = await api("/api/samples");
      samples.replaceChildren(...list.map((s) =>
        card(`/api/samples/${s.name}/thumb`, s.label, async () => {
          setStatus($("#upload-status"), "Copying sample…");
          const p = await api(`/api/samples/${s.name}`, { method: "POST" });
          setStatus($("#upload-status"), "");
          openPhoto(p.id);
        })));
      if (!list.length) samples.innerHTML = '<p class="empty">No sample photos found. Run scripts/build_route_samples.py.</p>';
    } catch (e) {
      samples.innerHTML = `<p class="empty">Couldn't load samples: ${e.message}</p>`;
    }
  }
}

function card(src, label, onClick) {
  const b = document.createElement("button");
  b.className = "card";
  const img = document.createElement("img");
  img.src = src; img.loading = "lazy"; img.alt = "";
  const span = document.createElement("span");
  span.textContent = label;
  b.append(img, span);
  b.addEventListener("click", onClick);
  return b;
}

$("#file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const status = $("#upload-status");
  setStatus(status, "Uploading…");
  try {
    const body = new FormData();
    body.append("file", file);
    const p = await api("/api/photos", { method: "POST", body });
    setStatus(status, "");
    openPhoto(p.id);
  } catch (err) {
    setStatus(status, `Upload failed: ${err.message}`, true);
  }
});

// ---------------------------------------------------------------- editor
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");

async function openPhoto(id) {
  let data;
  try {
    data = await api(`/api/photos/${id}`);
  } catch (e) {
    alert(`Couldn't open photo: ${e.message}`);
    return showHome();
  }
  const img = new Image();
  img.src = data.url;
  await img.decode();

  Object.assign(state, {
    photo: data, img, selected: -1, history: [], pending: [], rejected: [],
    holds: (data.climb.holds || []).map(({ x, y, role, polygon, auto = false, guessed = false }) =>
      ({ x, y, polygon, auto, guessed, role: role === "start" || role === "finish" ? role : "hold" })),
  });
  $("#climb-name").value = data.climb.name || "";
  $("#climb-grade").value = data.climb.grade || "";

  // Encode the photo for outlining right away so the first click is fast.
  const status = $("#save-status");
  setStatus(status, "Preparing outlines…");
  state.ready = api(`/api/photos/${id}/prepare`, { method: "POST" });
  state.ready.then(
    () => {
      if (state.photo?.id !== id) return;
      // A route named by its color with nothing marked yet: select its holds right away.
      if (!state.holds.length && $("#climb-name").value.trim()) autoSelect({ quiet: true });
      else if (status.textContent === "Preparing outlines…") setStatus(status, "Ready: click a hold");
    },
    (e) => { if (state.photo?.id === id) setStatus(status, `Outlining unavailable: ${e.message}`, true); },
  );

  if (!state.showHolds) toggleHolds();   // a newly opened photo always shows its holds
  $("#home").hidden = true;
  $("#editor").hidden = false;
  history.replaceState(null, "", `#/photo/${id}`);
  resize();
  fit();
  syncUI();
}

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const r = canvas.getBoundingClientRect();
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
  draw();
}

function fit() {
  if (!state.photo) return;
  const r = canvas.getBoundingClientRect();
  const s = Math.min(r.width / state.photo.width, r.height / state.photo.height) * 0.98;
  state.view = { s, tx: (r.width - state.photo.width * s) / 2, ty: (r.height - state.photo.height * s) / 2 };
  draw();
}

function zoomAt(sx, sy, factor) {
  const r = canvas.getBoundingClientRect();
  const fitS = Math.min(r.width / state.photo.width, r.height / state.photo.height);
  const v = state.view;
  const s = Math.min(Math.max(v.s * factor, fitS * 0.5), 12);
  v.tx = sx - (sx - v.tx) * (s / v.s);
  v.ty = sy - (sy - v.ty) * (s / v.s);
  v.s = s;
  draw();
}

function tracePolygon(poly) {
  const { s, tx, ty } = state.view;
  ctx.beginPath();
  poly.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x * s + tx, y * s + ty));
  ctx.closePath();
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.img) return;
  const { s, tx, ty } = state.view;
  ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * tx, dpr * ty);
  ctx.drawImage(state.img, 0, 0);

  // Outlines are drawn in screen space so line thickness stays constant while zooming.
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.lineJoin = "round";
  if (!state.showHolds) return;
  state.holds.forEach((h, i) => {
    tracePolygon(h.polygon);
    ctx.fillStyle = roleColor(h.role, i === state.selected ? 0.45 : 0.25);
    ctx.fill();
    ctx.lineWidth = 4; ctx.strokeStyle = "rgba(0,0,0,.65)"; ctx.stroke();
    ctx.lineWidth = 2.5; ctx.strokeStyle = roleColor(h.role); ctx.stroke();
    if (i === state.selected) {
      ctx.setLineDash([6, 4]); ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
      ctx.setLineDash([]);
    }
  });
  for (const p of state.pending) {   // clicks still being outlined
    const x = p.x * s + tx, y = p.y * s + ty;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,255,255,.9)"; ctx.fill();
    ctx.lineWidth = 3; ctx.strokeStyle = roleColor(state.role); ctx.stroke();
  }
}

function syncUI() {
  const sel = state.holds[state.selected];
  for (const b of document.querySelectorAll(".role")) {
    b.setAttribute("aria-checked", String(b.dataset.role === (sel ? sel.role : state.role)));
  }
  $("#delete").disabled = !sel;
  $("#smaller").disabled = $("#larger").disabled = !sel;
  $("#undo").disabled = !state.history.length;
  canvas.classList.toggle("busy", state.pending.length > 0);
  const n = { start: 0, finish: 0, hold: 0 };
  state.holds.forEach((h) => n[h.role]++);
  $("#counts").textContent =
    `${state.holds.length} holds · ${n.start} start · ${n.finish} finish · ${n.hold} hand or foot`;
  const reason = $("#reason");
  reason.hidden = !sel;
  if (sel) {
    const what = sel.role === "hold" ? "hand or foot hold" : `${sel.role} hold`;
    reason.textContent = `Selected: ${what}${sel.guessed ? " (detected)" : ""}`;
  }
  draw();
}

// The hold under a click. When outlines are nested (a hold on a volume), pick the smallest.
function hitTest(sx, sy) {
  const p = toImage(sx, sy);
  let best = -1, bestArea = Infinity;
  state.holds.forEach((h, i) => {
    if (pointInPolygon(p.x, p.y, h.polygon)) {
      const a = polygonArea(h.polygon);
      if (a < bestArea) { best = i; bestArea = a; }
    }
  });
  return best;
}

// Candidate outlines for a click, ordered small -> large, near-duplicates removed.
function bySize(candidates) {
  const out = [];
  for (const c of [...candidates].sort((a, b) => a.area - b.area)) {
    const prev = out[out.length - 1];
    if (!prev || c.area > prev.area * 1.08) out.push(c);
  }
  return out;
}

async function addHoldAt(p) {
  const photoId = state.photo.id, role = state.role;
  const marker = { x: p.x, y: p.y };
  state.pending.push(marker);
  syncUI();
  try {
    await state.ready;
    const { candidates } = await postJSON(`/api/photos/${photoId}/outline`, { x: p.x, y: p.y });
    if (state.photo?.id !== photoId) return;
    const best = candidates[0];                       // server sorts by model confidence
    const options = bySize(candidates);
    const hold = { x: Math.round(p.x), y: Math.round(p.y), role, polygon: best.polygon };
    alternatives.set(hold, { options, index: Math.max(0, options.findIndex((c) => c.area >= best.area)) });
    pushHistory();
    if (role !== "hold") {   // a start/finish you place replaces the app's guess for it
      for (const h of state.holds) if (h.guessed && h.role === role) { h.role = "hold"; h.guessed = false; }
    }
    state.holds.push(hold);
    changed();
  } catch (e) {
    if (state.photo?.id === photoId) setStatus($("#save-status"), `Couldn't outline: ${e.message}`, true);
  } finally {
    state.pending = state.pending.filter((m) => m !== marker);
    if (state.photo?.id === photoId) syncUI();
  }
}

async function resizeOutline(step) {
  const hold = state.holds[state.selected];
  if (!hold) return;
  let alt = alternatives.get(hold);
  if (!alt) {   // e.g. after reopening the photo: ask again at the original click point
    try {
      await state.ready;
      const { candidates } = await postJSON(`/api/photos/${state.photo.id}/outline`, { x: hold.x, y: hold.y });
      const options = bySize(candidates);
      const area = polygonArea(hold.polygon);
      let index = 0;
      options.forEach((c, i) => { if (Math.abs(c.area - area) < Math.abs(options[index].area - area)) index = i; });
      alt = { options, index };
      alternatives.set(hold, alt);
    } catch (e) {
      return setStatus($("#save-status"), `Couldn't outline: ${e.message}`, true);
    }
  }
  const next = alt.index + step;
  if (next < 0 || next >= alt.options.length) {
    return setStatus($("#save-status"), step < 0 ? "That's the smallest outline" : "That's the largest outline");
  }
  pushHistory();
  alt.index = next;
  hold.polygon = alt.options[next].polygon;
  changed();
}

// Select every hold of the route's color, read from the climb name ("Yellow route").
async function autoSelect({ quiet = false } = {}) {
  const photoId = state.photo?.id;
  const name = $("#climb-name").value.trim();
  const status = $("#save-status"), button = $("#autoselect");
  if (!photoId) return;
  if (!name) return setStatus(status, 'Name the climb by its color first, e.g. "Yellow route"', true);
  if (state.holds.length && !quiet &&
      !confirm(`Replace the ${state.holds.length} holds marked now with an automatic selection?`)) return;
  button.disabled = true;
  canvas.classList.add("busy");
  setStatus(status, `Finding the ${name.replace(/ route$/i, "").toLowerCase()} holds…`);
  try {
    await state.ready;
    const res = await postJSON(`/api/photos/${photoId}/autoselect`, { name });
    if (state.photo?.id !== photoId) return;
    pushHistory();                                       // one undo step brings back the old holds
    state.holds = res.holds.map((h) => ({ ...h, auto: true, guessed: h.role !== "hold" }));
    state.rejected = [];
    state.selected = -1;
    changed();
    state.notice = true;
    setStatus(status, res.holds.length
      ? `Selected ${res.holds.length} ${res.color} holds and detected the start (green) and finish (pink). ` +
        "Fix any mistakes: click a hold, then Delete, Start or Finish."
      : `Couldn't find ${res.color} holds. Click them to add them.`);
  } catch (e) {
    if (state.photo?.id === photoId) setStatus(status, quiet ? "Ready: click a hold" : `Auto-select failed: ${e.message}`, !quiet);
  } finally {
    button.disabled = false;
    canvas.classList.toggle("busy", state.pending.length > 0);
  }
}
$("#autoselect").addEventListener("click", () => autoSelect());

function changed() {
  syncUI();
  clearTimeout(state.saveTimer);
  state.notice = false;   // a message from auto-select stays up until the next edit
  setStatus($("#save-status"), "Unsaved…");
  state.saveTimer = setTimeout(save, 600);
}

async function save() {
  if (!state.photo) return;
  state.saveTimer = null;
  const status = $("#save-status");
  if (!state.notice) setStatus(status, "Saving…");
  try {
    const res = await api(`/api/photos/${state.photo.id}/climb`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: $("#climb-name").value, grade: $("#climb-grade").value, holds: JSON.parse(snapshot()),
      }),
    });
    if (!state.notice) setStatus(status, res.warnings.length ? `Saved · ${res.warnings[0]}` : "Saved");
  } catch (e) {
    setStatus(status, `Save failed: ${e.message}`, true);
  }
}

// ---------------------------------------------------------------- pointer input
// Click: outline a new hold, or select an existing one. Drag: pan. Pinch / scroll: zoom.
const pointers = new Map();
let gesture = null;

canvas.addEventListener("pointerdown", (e) => {
  if (!state.photo) return;
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, stagePoint(e));
  if (pointers.size === 1) {
    const p = stagePoint(e);
    gesture = { kind: "single", start: p, last: p, moved: false };
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    gesture = { kind: "pinch", dist: Math.hypot(a.x - b.x, a.y - b.y), mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } };
  }
});

canvas.addEventListener("pointermove", (e) => {
  if (!pointers.has(e.pointerId) || !gesture) return;
  const p = stagePoint(e);
  pointers.set(e.pointerId, p);

  if (gesture.kind === "pinch" && pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const dist = Math.hypot(a.x - b.x, a.y - b.y);
    const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    state.view.tx += mid.x - gesture.mid.x;
    state.view.ty += mid.y - gesture.mid.y;
    zoomAt(mid.x, mid.y, dist / gesture.dist);
    Object.assign(gesture, { dist, mid });
    return;
  }
  if (gesture.kind !== "single") return;
  if (!gesture.moved && Math.hypot(p.x - gesture.start.x, p.y - gesture.start.y) < 6) return;
  gesture.moved = true;
  state.view.tx += p.x - gesture.last.x;
  state.view.ty += p.y - gesture.last.y;
  gesture.last = p;
  draw();
});

function endPointer(e) {
  if (!pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (!gesture) return;
  if (gesture.kind === "single" && e.type === "pointerup" && !gesture.moved && state.showHolds) {
    const hit = hitTest(gesture.start.x, gesture.start.y);
    if (hit >= 0) {
      state.selected = hit === state.selected ? -1 : hit;   // click again to deselect
      syncUI();
    } else {
      const ip = toImage(gesture.start.x, gesture.start.y);
      state.selected = -1;
      if (insidePhoto(ip)) addHoldAt(ip);
      syncUI();
    }
  }
  // After a pinch, ignore the remaining finger until it lifts (avoids accidental clicks).
  gesture = pointers.size ? { kind: "none" } : null;
}
canvas.addEventListener("pointerup", endPointer);
canvas.addEventListener("pointercancel", endPointer);

canvas.addEventListener("wheel", (e) => {
  if (!state.photo) return;
  e.preventDefault();
  const p = stagePoint(e);
  zoomAt(p.x, p.y, Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)));  // ctrlKey = trackpad pinch
}, { passive: false });

// ---------------------------------------------------------------- toolbar
function setRole(role) {
  const sel = state.holds[state.selected];
  if (sel && sel.role !== role) {
    pushHistory();
    // Your pick replaces the app's guess for that role (e.g. a new finish demotes the
    // guessed finish back to a plain hold).
    if (role !== "hold") {
      for (const h of state.holds) if (h.guessed && h.role === role) { h.role = "hold"; h.guessed = false; }
    }
    sel.role = role;
    sel.guessed = false;
    changed();
  }
  state.role = role;   // also becomes the type for the next new hold
  syncUI();
}
for (const b of document.querySelectorAll(".role")) b.addEventListener("click", () => setRole(b.dataset.role));

async function deleteSelected() {
  if (state.selected < 0) return;
  const removed = state.holds[state.selected];
  pushHistory();
  state.holds.splice(state.selected, 1);
  state.selected = -1;
  changed();
  if (!removed.auto) return;

  // Deleting an auto-selected hold usually means "that's another route": also drop the
  // auto-selected holds that look like it. Same undo step as the delete itself.
  state.rejected.push(removed.polygon);
  const photoId = state.photo.id;
  const candidates = state.holds.filter((h) => h.auto);
  try {
    const res = await postJSON(`/api/photos/${photoId}/lookalikes`,
      { keep: candidates.map((h) => h.polygon), deleted: state.rejected });
    if (state.photo?.id !== photoId || !res.remove.length) return;
    const drop = new Set(res.remove.map((i) => candidates[i]));
    state.holds = state.holds.filter((h) => !drop.has(h));
    changed();
    state.notice = true;
    const one = drop.size === 1;
    setStatus($("#save-status"), `Also removed ${drop.size} hold${one ? " that looks" : "s that look"} like ` +
      "the one you deleted (probably another route). ⌘Z brings them back.");
  } catch (e) {
    setStatus($("#save-status"), `Couldn't check for look-alike holds: ${e.message}`, true);
  }
}
function undo() {
  if (!state.history.length) return;
  const prev = state.history.pop();
  state.holds = JSON.parse(prev.holds);
  state.rejected.length = Math.min(state.rejected.length, prev.rejected);
  state.selected = -1;
  changed();
}
$("#delete").addEventListener("click", deleteSelected);
$("#undo").addEventListener("click", undo);
$("#smaller").addEventListener("click", () => resizeOutline(-1));
$("#larger").addEventListener("click", () => resizeOutline(+1));
$("#fit").addEventListener("click", fit);

function toggleHolds() {
  state.showHolds = !state.showHolds;
  if (!state.showHolds) state.selected = -1;
  const b = $("#toggle-holds");
  b.textContent = state.showHolds ? "Hide holds" : "Show holds";
  b.setAttribute("aria-pressed", String(state.showHolds));
  canvas.style.cursor = state.showHolds ? "" : "grab";
  syncUI();
}
$("#toggle-holds").addEventListener("click", toggleHolds);
$("#back").addEventListener("click", async () => {
  if (state.saveTimer) { clearTimeout(state.saveTimer); await save(); }
  showHome();
});
for (const id of ["#climb-name", "#climb-grade"]) $(id).addEventListener("input", changed);

$("#export").addEventListener("click", () => {
  const data = {
    photo_id: state.photo.id, width: state.photo.width, height: state.photo.height,
    name: $("#climb-name").value, grade: $("#climb-grade").value, holds: JSON.parse(snapshot()),
  };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  a.download = `climb-${state.photo.id}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});

document.addEventListener("keydown", (e) => {
  if ($("#editor").hidden || e.target.matches("input")) return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const i = ["1", "2", "3"].indexOf(e.key);
  if (i >= 0) setRole(ROLE_KEYS[i]);
  else if (e.key === "[") resizeOutline(-1);
  else if (e.key === "]") resizeOutline(+1);
  else if (e.key === "Backspace" || e.key === "Delete") { e.preventDefault(); deleteSelected(); }
  else if (e.key === "Escape") { state.selected = -1; syncUI(); }
  else if (e.key.toLowerCase() === "f") fit();
  else if (e.key.toLowerCase() === "h") toggleHolds();
});

window.addEventListener("resize", () => { if (state.photo) resize(); });

// ---------------------------------------------------------------- boot
function route() {
  const m = location.hash.match(/^#\/photo\/([a-f0-9]{12})$/);
  if (m) { if (m[1] !== state.photo?.id) openPhoto(m[1]); }
  else if (state.photo) showHome();
}
window.addEventListener("hashchange", route);
if (location.hash) route(); else showHome();

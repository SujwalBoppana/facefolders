"use strict";
// facefolders web front end. Originals stay in the browser; only downscaled
// copies are uploaded, one per request, and the server keeps only face data.

const $ = (id) => document.getElementById(id);
const state = {
  photos: [],          // {id, file, path, scale}  scale = uploaded width / original width
  refs: [],            // {name, file}
  job: null,
  maxSide: 1600,
  result: null,        // {people:[{id, photos, faces}], unknown, no_faces}
  names: {},           // group id -> name typed by the user
  cancelled: false,
};
const IMAGE_RE = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif)$/i;

// ---------- picking ----------
function addFiles(list) {
  let added = 0, skipped = 0;
  for (const f of list) {
    if (!(f.type.startsWith("image/") || IMAGE_RE.test(f.name))) { skipped++; continue; }
    state.photos.push({ id: "p" + state.photos.length, file: f, path: f.webkitRelativePath || f.name, scale: null });
    added++;
  }
  let text = state.photos.length ? `${plural(state.photos.length, "photo")} selected.` : "";
  if (!added && skipped) text = `No photos found in what you chose (${plural(skipped, "file")} skipped). Pick JPG, PNG, WEBP or HEIC photos.`;
  $("picked").textContent = text;
  updateStart();
}
for (const id of ["pick-folder", "pick-files"]) {
  $(id).addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
}

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => {
  e.preventDefault(); drop.classList.remove("over");
  const items = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (!items.length) return addFiles(e.dataTransfer.files);
  const files = [];
  async function walk(entry, prefix) {
    if (entry.isFile) {
      const f = await new Promise((res, rej) => entry.file(res, rej));
      Object.defineProperty(f, "webkitRelativePath", { value: prefix + f.name });
      files.push(f);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        for (const child of batch) await walk(child, prefix + entry.name + "/");
      } while (batch.length);
    }
  }
  for (const it of items) await walk(it, "");
  addFiles(files);
});

function mode() { return document.querySelector("input[name=mode]:checked").value; }
function syncMode() { $("refs").hidden = mode() !== "find"; updateStart(); }
document.querySelectorAll("input[name=mode]").forEach((r) => r.addEventListener("change", syncMode));
// Browsers can restore the last choice after a reload, so match the page to it.
window.addEventListener("pageshow", syncMode);

$("ref-files").addEventListener("change", (e) => {
  const typed = $("ref-name").value.trim();
  for (const f of e.target.files) {
    // No name typed: use the photo's file name, which can be changed later.
    const name = typed || f.name.replace(/\.[^.]+$/, "").slice(0, 60) || "Person";
    state.refs.push({ name, file: f });
  }
  hideError();
  e.target.value = ""; $("ref-name").value = "";
  renderRefs(); updateStart();
});
function renderRefs() {
  const box = $("ref-list"); box.textContent = "";
  state.refs.forEach((r, i) => {
    const row = document.createElement("div"); row.className = "ref-row";
    const img = document.createElement("img"); img.src = URL.createObjectURL(r.file); img.alt = "";
    const label = document.createElement("span"); label.textContent = `${r.name}: ${r.file.name}`;
    const rm = document.createElement("button"); rm.className = "btn ghost"; rm.textContent = "Remove";
    rm.onclick = () => { state.refs.splice(i, 1); renderRefs(); updateStart(); };
    row.append(img, label, rm); box.append(row);
  });
}
function updateStart() {
  let why = "";
  if (!state.photos.length) why = "Choose a folder or photos to start.";
  else if (mode() === "find" && !state.refs.length) why = "Add a photo of each person you want to find.";
  $("start").disabled = Boolean(why);
  $("start-hint").textContent = why;
}
for (const [id, out, digits] of [["threshold", "threshold-val", 2], ["find-threshold", "find-threshold-val", 2]]) {
  $(id).addEventListener("input", () => { $(out).textContent = Number($(id).value).toFixed(digits); });
}

// ---------- api ----------
async function api(method, url, body, headers) {
  const res = await fetch(url, { method, body, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Server error ${res.status}`);
  return data;
}

async function downscale(file, maxSide) {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
    const w = Math.round(bmp.width * scale), h = Math.round(bmp.height * scale);
    const canvas = document.createElement("canvas"); canvas.width = w; canvas.height = h;
    canvas.getContext("2d").drawImage(bmp, 0, 0, w, h);
    bmp.close();
    const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.88));
    return { blob, scale };
  } catch {
    return null; // this browser can't decode it (e.g. HEIC outside Safari); originals are never uploaded
  }
}

async function pool(items, size, worker) {
  let next = 0;
  const runners = Array.from({ length: size }, async () => {
    while (next < items.length && !state.cancelled) { const i = next++; await worker(items[i], i); }
  });
  await Promise.all(runners);
}

// ---------- run ----------
$("start").addEventListener("click", run);
$("cancel").addEventListener("click", () => { state.cancelled = true; endSession(); location.reload(); });

async function run() {
  hideError(); state.cancelled = false;
  $("step-run").hidden = false; $("step-results").hidden = true; $("start").disabled = true;
  endSession();  // free the last run's session, so repeated runs don't hit the per-person limit
  try {
    const job = await api("POST", "/api/jobs");
    state.job = job.job; state.maxSide = job.max_side;
    // Keep the server busy: send a few more photos at once than it analyses at once.
    const inFlight = Math.max(3, Math.min(10, (job.parallel || 2) + 2));
    $("ttl").textContent = Math.round(job.ttl_seconds / 60);

    for (const r of state.refs) {
      const small = await downscale(r.file, state.maxSide);
      if (!small) { showError(`${r.name}: this browser can't open ${r.file.name}. Try a JPG or PNG.`); continue; }
      const blob = small.blob;
      const res = await api("PUT", `/api/jobs/${state.job}/references/${encodeURIComponent(r.name)}`, blob,
        { "Content-Type": blob.type || "application/octet-stream" });
      if (!res.ok) showError(`${r.name}: ${res.detail}`);
    }

    const total = state.photos.length, started = Date.now();
    let done = 0, failed = 0, undecodable = 0;
    await pool(state.photos, inFlight, async (p) => {
      const small = await downscale(p.file, state.maxSide);
      if (!small) undecodable++;
      try {
        if (!small) throw new Error("can't decode");
        const { blob, scale } = small;
        p.scale = scale;
        await api("PUT", `/api/jobs/${state.job}/photos/${p.id}`, blob, { "Content-Type": blob.type || "application/octet-stream" });
      } catch { failed++; }
      done++;
      $("progress").value = done / total;
      const left = ((Date.now() - started) / done) * (total - done) / 1000;
      $("progress-text").textContent = `${done} of ${plural(total, "photo")}` + (failed ? `, ${failed} couldn't be read` : "") +
        (done < total ? `, about ${left < 90 ? Math.ceil(left) + " s" : Math.ceil(left / 60) + " min"} left` : "");
    });
    if (state.cancelled) return;
    if (undecodable) {
      showError(`${plural(undecodable, "photo")} couldn't be opened in this browser` +
        " (often iPhone HEIC photos outside Safari). Try Safari, convert them to JPG, or use the command line.");
    }
    if (done - failed === 0) return;
    await group();
  } catch (err) {
    showError(err.message);
  } finally {
    if (!state.cancelled) updateStart();  // turn Sort back on, so you can sort again or switch modes
  }
}

async function group() {
  const body = mode() === "find"
    ? { threshold: Number($("find-threshold").value) }
    : { threshold: Number($("threshold").value), min_photos: Number($("min-photos").value) };
  state.result = await api("POST", `/api/jobs/${state.job}/${mode()}`, JSON.stringify(body), { "Content-Type": "application/json" });
  $("step-run").hidden = true; $("step-results").hidden = false;
  renderResults();
}
$("regroup").addEventListener("click", () => group().catch((e) => showError(e.message)));

// ---------- results ----------
const byId = () => Object.fromEntries(state.photos.map((p) => [p.id, p]));

function groupsForSaving() {
  const r = state.result, out = [];
  for (const g of r.people) out.push({ name: (state.names[g.id] || g.id).trim() || g.id, photos: g.photos });
  if (r.unknown && r.unknown.length) out.push({ name: "_unknown", photos: r.unknown });
  if (r.no_faces && r.no_faces.length) out.push({ name: "_no_faces", photos: r.no_faces });
  return out;
}

function renderResults() {
  const box = $("people"); box.textContent = "";
  $("save-text").textContent = ""; $("regroup").disabled = false;
  const photos = byId();
  for (const g of state.result.people) {
    const card = document.createElement("div"); card.className = "person";
    const faces = document.createElement("div"); faces.className = "faces";
    for (const f of g.faces.slice(0, 3)) {
      const c = document.createElement("canvas"); c.width = 112; c.height = 112; faces.append(c);
      drawFace(c, photos[f.photo], f.bbox);
    }
    const input = document.createElement("input"); input.placeholder = g.id; input.value = state.names[g.id] || "";
    input.setAttribute("aria-label", `Name for ${g.id}`);
    input.addEventListener("input", () => { state.names[g.id] = input.value.replace(/[\\/:*?"<>|]/g, "").slice(0, 60); });
    const count = document.createElement("div"); count.className = "count"; count.textContent = plural(g.photos.length, "photo");
    card.append(faces, input, count); box.append(card);
  }
  for (const [key, label] of [["unknown", "Not recognised"], ["no_faces", "No faces"]]) {
    const list = state.result[key];
    if (!list || !list.length) continue;
    const card = document.createElement("div"); card.className = "person special";
    card.innerHTML = `<b></b><div class="count"></div>`;
    card.querySelector("b").textContent = label;
    card.querySelector(".count").textContent = plural(list.length, "photo");
    box.append(card);
  }
  if (!state.result.people.length) $("save-text").textContent = "No people found. Try a higher grouping strictness, or add clearer reference photos.";
}

async function drawFace(canvas, photo, bbox) {
  if (!photo || !photo.scale) return;
  try {
    const bmp = await createImageBitmap(photo.file, { imageOrientation: "from-image" });
    const [x1, y1, x2, y2] = bbox.map((v) => v / photo.scale);
    const side = Math.max(x2 - x1, y2 - y1) * 1.5, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    canvas.getContext("2d").drawImage(bmp, cx - side / 2, cy - side / 2, side, side, 0, 0, canvas.width, canvas.height);
    bmp.close();
  } catch { /* preview is optional */ }
}

function uniqueName(used, name) {
  const dot = name.lastIndexOf("."), stem = dot > 0 ? name.slice(0, dot) : name, ext = dot > 0 ? name.slice(dot) : "";
  let candidate = name, n = 1;
  while (used.has(candidate.toLowerCase())) candidate = `${stem}_${++n}${ext}`;
  used.add(candidate.toLowerCase());
  return candidate;
}

// ---------- save to a folder (Chrome, Edge) ----------
$("save-folder").addEventListener("click", async () => {
  if (!window.showDirectoryPicker) { $("save-text").textContent = "This browser can't save folders directly. Use Download ZIP instead."; return; }
  try {
    const root = await window.showDirectoryPicker({ mode: "readwrite" });
    const photos = byId(); let n = 0;
    for (const g of groupsForSaving()) {
      const dir = await root.getDirectoryHandle(g.name, { create: true });
      const used = new Set();
      for (const id of g.photos) {
        const p = photos[id];
        const fh = await dir.getFileHandle(uniqueName(used, p.file.name), { create: true });
        const w = await fh.createWritable(); await w.write(p.file); await w.close();
        $("save-text").textContent = `Saved ${++n} files...`;
      }
    }
    $("save-text").textContent = `Saved ${n} files. Your session has been deleted from the server.`;
    endSession();
  } catch (e) { if (e.name !== "AbortError") showError(e.message); }
});

// ---------- ZIP (store only, built from the original files) ----------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
async function crc32(file) {
  let crc = 0xffffffff;
  const reader = file.stream().getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    for (let i = 0; i < value.length; i++) crc = CRC_TABLE[(crc ^ value[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
function u16(v) { return [v & 0xff, (v >>> 8) & 0xff]; }
function u32(v) { return [v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff]; }

$("save-zip").addEventListener("click", async () => {
  const photos = byId(), enc = new TextEncoder(), parts = [], central = [];
  let offset = 0, count = 0, total = 0;
  const entries = [];
  for (const g of groupsForSaving()) {
    const used = new Set();
    for (const id of g.photos) entries.push({ path: `${g.name}/${uniqueName(used, photos[id].file.name)}`, file: photos[id].file });
  }
  for (const e of entries) total += e.file.size;
  if (total > 3.9e9 || entries.length > 65000) { $("save-text").textContent = "That's too much for one ZIP file. Use Save to a folder instead."; return; }
  for (const e of entries) {
    const name = enc.encode(e.path), crc = await crc32(e.file), size = e.file.size;
    const local = new Uint8Array([...u32(0x04034b50), ...u16(20), ...u16(0x0800), ...u16(0), ...u16(0), ...u16(0x21),
      ...u32(crc), ...u32(size), ...u32(size), ...u16(name.length), ...u16(0)]);
    parts.push(local, name, e.file);
    central.push(new Uint8Array([...u32(0x02014b50), ...u16(20), ...u16(20), ...u16(0x0800), ...u16(0), ...u16(0), ...u16(0x21),
      ...u32(crc), ...u32(size), ...u32(size), ...u16(name.length), ...u16(0), ...u16(0), ...u16(0), ...u16(0), ...u32(0), ...u32(offset)]), name);
    offset += local.length + name.length + size;
    $("save-text").textContent = `Preparing ZIP: ${++count} of ${entries.length}`;
  }
  const centralSize = central.reduce((s, p) => s + p.length, 0);
  const end = new Uint8Array([...u32(0x06054b50), ...u16(0), ...u16(0), ...u16(entries.length), ...u16(entries.length),
    ...u32(centralSize), ...u32(offset), ...u16(0)]);
  const blob = new Blob([...parts, ...central, end], { type: "application/zip" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "facefolders.zip"; a.click();
  const folders = new Set(entries.map((e) => e.path.split("/")[0])).size;
  $("save-text").textContent = `ZIP ready: ${plural(entries.length, "file")} in ${plural(folders, "folder")}. Your session has been deleted from the server.`;
  endSession();
});

// ---------- privacy ----------
function endSession() {
  $("regroup").disabled = true;  // grouping again needs the face data that was just deleted
  if (!state.job) return;
  const id = state.job; state.job = null;
  navigator.sendBeacon(`/api/jobs/${id}/delete`);
}
$("delete").addEventListener("click", () => { endSession(); $("save-text").textContent = "Deleted. Nothing about your photos is left on the server."; });
window.addEventListener("pagehide", endSession);

function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }
function showError(msg) { $("error").textContent = msg; $("error").hidden = false; }
function hideError() { $("error").hidden = true; }

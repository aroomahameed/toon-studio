const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const AGENTS = {
  writer: { emoji: "✍️", name: "Writer" },
  designer: { emoji: "🎨", name: "Designer" },
  director: { emoji: "🎬", name: "Director" },
  critic: { emoji: "🧐", name: "Critic" },
  art_director: { emoji: "🖌️", name: "Art Dir." },
};
const STAGES = [
  ["story", "Story"], ["design", "Characters"], ["board", "Storyboard"], ["art", "Art direction"],
  ["sheets", "Model sheets"], ["keyframes", "Scenes"], ["render", "Animate"], ["assemble", "Final cut"],
];
const EXAMPLES = [
  "A shy cloud who is afraid to rain, until the garden below needs help",
  "A robot vacuum dreams of becoming a dancer",
  "Two snails race across a kitchen to rescue a lost cookie",
  "A tiny dragon who sneezes bubbles instead of fire",
];

// ---------- init ----------
$("#num").oninput = (e) => { $("#nOut").textContent = e.target.value; estimate(); };
$("#examples").innerHTML = EXAMPLES.map((x) => `<span class="chip">${esc(x)}</span>`).join("");
$("#examples").onclick = (e) => { if (e.target.classList.contains("chip")) $("#premise").value = e.target.textContent; };

let CFG = null;
fetch("/api/config").then((r) => r.json()).then((c) => {
  CFG = c;
  const b = [];
  if (c.demo) b.push(`<span class="badge demo">DEMO · mock agents</span>`);
  else b.push(`<span class="badge">LLM: ${esc(c.models.writer)}</span>`);
  b.push(`<span class="badge">${c.animation_ready ? "🎞 AI animation ready" : "🎞 preview only"}</span>`,
         `<span class="badge">voice: ${esc(c.voice)}</span>`);
  $("#badges").innerHTML = b.join("");
  const opts = Object.entries(c.presets).map(([k, p]) =>
    `<option value="${k}" ${c.animation_ready ? "" : "disabled"}>${esc(p.label)}${p.native ? ` — $${p.price_per_sec.toFixed(2)}/s` : ` — ~$${p.price_per_clip.toFixed(2)}/clip`}</option>`);
  opts.push(`<option value="preview">Preview · camera moves only — free</option>`);
  $("#quality").innerHTML = opts.join("");
  $("#quality").value = c.default_quality;
  $("#notice").classList.toggle("hidden", c.animation_ready);
  estimate();
});
function estimate() {
  if (!CFG) return;
  const q = $("#quality").value, n = +$("#num").value, p = CFG.presets[q];
  $("#num").closest("label").style.display = p && p.native ? "none" : "";
  $("#lenWrap").style.display = p && p.native ? "" : "none";
  if (!p) { $("#estimate").innerHTML = "Free preview · characters won't move"; return; }
  if (p.native) {
    [...$("#filmLen").options].forEach((o) => (o.disabled = !(o.value in p.durations)));
    if (!(($("#filmLen").value) in p.durations)) $("#filmLen").value = Object.keys(p.durations).pop();
    const len = +$("#filmLen").value, secs = +(p.durations[len] || len);
    const total = p.price_per_sec * secs + (CFG.image_per_scene || 0) + 0.02;
    const scenes = { 10: 3, 15: 4, 20: 5 }[len];
    $("#estimate").innerHTML = `Estimated <b>~$${total.toFixed(2)}</b> for a ${secs}-second film<br>
      <span class="muted">${scenes} scenes · voices, lip-sync & sound generated together · takes a few minutes</span>`;
    return;
  }
  const img = CFG.image_per_scene || 0, extra = 0.01;  // + character sheets & LLM
  const [smin, smax] = CFG.shots_per_scene || [2, 3];
  const lo = n * (smin * p.price_per_clip + img) + extra;
  const hi = n * (smax * p.price_per_clip + img) + extra;
  $("#estimate").innerHTML = `Estimated <b>$${lo.toFixed(2)}–$${hi.toFixed(2)}</b> for ${n} scenes<br>
    <span class="muted">an action shot + a talking shot per line (${smin}–${smax} clips per scene)${CFG.consistency === "reference" ? " · consistent characters" : ""}</span>`;
}
$("#quality").onchange = estimate;
$("#filmLen").onchange = estimate;
loadGallery();

// ---------- run ----------
$("#form").onsubmit = async (e) => {
  e.preventDefault();
  const body = {
    premise: $("#premise").value.trim(), style: $("#style").value,
    audience: $("#audience").value, num_scenes: +$("#num").value, quality: $("#quality").value,
    film_seconds: +$("#filmLen").value,
  };
  $("#go").disabled = true; $("#go").textContent = "Agents at work… (AI animation takes a few minutes)";
  resetStudio();
  const r = await fetch("/api/cartoons", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { log("system", `Request rejected: ${await r.text()}`, true); return done(); }
  const { id } = await r.json();
  const es = new EventSource(`/api/cartoons/${id}/events`);
  es.onmessage = (m) => handle(JSON.parse(m.data), es);
  es.onerror = () => { es.close(); done(); };
};

function resetStudio() {
  $("#studio").classList.remove("hidden");
  $("#stages").innerHTML = STAGES.map(([k, l]) => `<div class="stage" data-s="${k}">${l}</div>`).join("");
  $("#agents").innerHTML = Object.entries(AGENTS).map(([k, a]) =>
    `<div class="agent" data-a="${k}"><span class="emoji">${a.emoji}</span>${a.name}</div>`).join("");
  document.querySelector(".dl")?.remove();
  $("#log").innerHTML = ""; $("#board").innerHTML = ""; $("#castCard").classList.add("hidden");
  $("#player").className = "player empty"; $("#player").textContent = "Your cartoon will appear here…";
  renderCost({ total_usd: 0 });
  $("#studio").scrollIntoView({ behavior: "smooth" });
}
function done() { $("#go").disabled = false; $("#go").textContent = "✨ Make my cartoon"; }

function log(who, msg, warn = false) {
  const el = $("#log");
  el.insertAdjacentHTML("beforeend", `<div class="${warn ? "warn" : ""}"><span class="who">[${esc(who)}]</span> ${esc(msg)}</div>`);
  el.scrollTop = el.scrollHeight;
}

function setStage(stage) {
  let passed = true;
  document.querySelectorAll(".stage").forEach((s) => {
    if (s.dataset.s === stage) { s.className = "stage active"; passed = false; }
    else s.className = "stage" + (passed ? " done" : "");
  });
}

function handle(e, es) {
  switch (e.type) {
    case "stage": setStage(e.stage); log("studio", e.label + "…"); break;
    case "agent": {
      document.querySelectorAll(".agent").forEach((a) => a.classList.remove("working"));
      const card = document.querySelector(`.agent[data-a="${e.agent}"]`);
      const finished = e.data !== undefined;
      if (card) card.className = "agent " + (finished ? "done" : "working");
      log(e.title, e.message, e.level === "warn");
      if (e.agent === "director" && finished) renderBoard(e.data.scenes);
      if (e.agent === "designer" && finished) renderCast(e.data.characters);
      break;
    }
    case "scene": updateScene(e); break;
    case "character": showCharacterSheet(e); log("studio", `Model sheet ready: ${e.name}`); break;
    case "cost": renderCost(e.cost); break;
    case "quality": log("studio", `Animation: ${e.label}`); break;
    case "warn": log("warning", e.message, true); break;
    case "error": log("error", e.message, true); es.close(); done(); break;
    case "done": {
      document.querySelectorAll(".stage").forEach((s) => (s.className = "stage done"));
      showCartoon(e.cartoon); es.close(); done(); loadGallery(); break;
    }
  }
}

function renderBoard(scenes) {
  $("#board").innerHTML = scenes.map((s) => `
    <div class="scene" id="scene-${s.index}">
      <div class="img"><span class="tag">#${s.index}</span><span class="status">queued</span>
        ${s.image_path ? `<img src="${esc(s.image_path)}" alt="">` : "drawing…"}</div>
      <div class="body"><div class="cam">🎥 ${esc(s.camera.replace("_", " "))} · 📍 ${esc(s.location || s.setting)}</div>
        <div class="act">${esc(s.action)}</div>
        ${s.lines.map((l) => `<div class="ln"><b>${esc(l.speaker)}${l.to ? ` → ${esc(l.to)}` : ""}:</b> ${esc(l.text)}
          ${l.emotion && l.speaker !== "Narrator" ? `<span class="emo">(${esc(l.emotion)})</span>` : ""}</div>`).join("")}</div>
    </div>`).join("");
}

function updateScene(e) {
  const el = document.getElementById(`scene-${e.index}`);
  if (!el) return;
  el.querySelector(".status").textContent = { keyframe: "🖼 keyframe", done: "✅ done" }[e.status] || `🎞 ${e.status}`;
  if (e.image) {
    const box = el.querySelector(".img");
    box.querySelectorAll("img").forEach((i) => i.remove());
    [...box.childNodes].filter((n) => n.nodeType === 3).forEach((n) => n.remove());
    box.insertAdjacentHTML("beforeend", `<img src="${esc(e.image)}" alt="">`);
  }
}

function renderCast(chars) {
  $("#castCard").classList.remove("hidden");
  $("#cast").innerHTML = chars.map((c) => `<div class="who-card" id="cast-${esc(c.name)}">
    <div class="sheet">${c.ref_image ? `<img src="${esc(c.ref_image)}" alt="">` : "model sheet…"}</div>
    <h3>${esc(c.name)} <span class="muted">· ${esc(c.age || "")} ${esc(c.gender || "")} ${esc(c.species || "")}</span></h3>
    <div class="muted">🎙 ${esc(c.voice)} ${c.voice_pitch && c.voice_pitch !== "+0Hz" ? esc(c.voice_pitch) : ""}</div>
    <p>${esc(c.visual)}</p></div>`).join("");
}

function showCharacterSheet(e) {
  const box = document.querySelector(`#cast-${CSS.escape(e.name)} .sheet`);
  if (box) box.innerHTML = `<img src="${esc(e.image)}" alt="">`;
}

function renderCost(c) {
  $("#costTotal").textContent = `$${(c.total_usd || 0).toFixed(4)}`;
  if (c.llm_calls === undefined) { $("#costRows").innerHTML = ""; return; }
  const rows = [
    ["LLM calls", c.llm_calls], ["Tokens in / out", `${c.input_tokens} / ${c.output_tokens}`],
    ["LLM", `$${c.llm_usd.toFixed(4)}`], [`Images (${c.images})`, `$${c.image_usd.toFixed(4)}`],
    [`AI video clips (${c.video_clips})`, `$${c.video_usd.toFixed(4)}`],
  ];
  $("#costRows").innerHTML = rows.map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join("");
}

function showCartoon(c) {
  $("#player").className = "player";
  $("#player").innerHTML = `<video src="${esc(c.video_url)}" poster="${esc(c.thumbnail_url)}" controls autoplay></video>`;
  const dl = document.querySelector(".dl") || document.createElement("a");
  dl.className = "dl"; dl.href = c.video_url; dl.download = `${c.title}.mp4`;
  dl.textContent = `⬇ Download "${c.title}" (${c.duration}s)`;
  $("#player").after(dl);
  if (c.scenes) { renderBoard(c.scenes); c.scenes.forEach((s) => updateScene({ index: s.index, status: "done" })); }
  if (c.characters) renderCast(c.characters);
  if (c.cost) renderCost(c.cost);
}

async function loadGallery() {
  const items = await fetch("/api/cartoons").then((r) => r.json()).catch(() => []);
  if (!items.length) return;
  $("#gallery").innerHTML = items.map((i) => `
    <div class="gitem" data-id="${esc(i.id)}"><img src="${esc(i.thumbnail_url)}" alt="">
      <div><b>${esc(i.title)}</b><br><span class="muted">${i.duration}s · $${(i.cost || 0).toFixed(4)}</span></div></div>`).join("");
  document.querySelectorAll(".gitem").forEach((g) => (g.onclick = async () => {
    const c = await fetch(`/api/cartoons/${g.dataset.id}`).then((r) => r.json());
    resetStudio(); document.querySelectorAll(".stage").forEach((s) => (s.className = "stage done"));
    showCartoon(c);
  }));
}

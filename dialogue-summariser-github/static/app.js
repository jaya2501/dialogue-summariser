// Real-time front end: live input stats, AJAX predictions, health polling, dataset simulation.
(() => {
  const $ = (id) => document.getElementById(id);
  const ta = $("dialogue"), form = $("form"), go = $("go");
  const SAMPLES = JSON.parse($("samples-data").textContent || "[]");
  const fmt = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));
  let busy = false;

  // ---------- live input statistics ----------
  function stats() {
    const t = ta.value;
    const words = (t.match(/\S+/g) || []).length;
    const tagTurns = t.match(/#Person\s?\d#:/g) || [];
    const lines = t.split(/\n/).filter((l) => /^\s*[A-Za-z][\w .'\-]{0,30}?\s*:\s*\S/.test(l));
    const turns = tagTurns.length || lines.length;
    const speakers = tagTurns.length
      ? new Set(tagTurns.map((s) => s.replace(/\s/g, ""))).size
      : new Set(lines.map((l) => l.split(":")[0].trim())).size;
    const tokens = Math.round(words * 1.62);
    $("st-words").textContent = words;
    $("st-turns").textContent = turns;
    $("st-speakers").textContent = speakers;
    $("st-tokens").textContent = tokens;
    const bar = $("st-tokbar");
    bar.style.width = Math.min(100, (tokens / 512) * 100) + "%";
    bar.classList.toggle("over", tokens > 512);
  }
  ta.addEventListener("input", stats);
  stats();

  // ---------- health polling ----------
  async function health() {
    const box = $("status");
    try {
      const h = await fetch("/health", { cache: "no-store" }).then((r) => r.json());
      box.classList.remove("down");
      $("status-text").textContent = busy ? "Model busy" : "Model online";
      $("status-meta").textContent = `${h.run || ""} · ${h.device || "cpu"}`;
    } catch {
      box.classList.add("down");
      $("status-text").textContent = "Server offline";
    }
  }
  health();
  setInterval(health, 10000);

  // ---------- result rendering ----------
  const state = (s) => { const el = $("state"); el.textContent = s; el.className = "state " + s; };
  function show(which) {
    $("idle").hidden = which !== "idle";
    $("running").hidden = which !== "running";
    $("result").hidden = which !== "result";
  }
  function setError(msg) {
    const slot = $("error-slot");
    slot.innerHTML = "";
    if (!msg) return;
    const div = document.createElement("div");
    div.className = "error"; div.setAttribute("role", "alert");
    const s = document.createElement("strong"); s.textContent = "Can't summarise this input.";
    div.append(s, " " + msg);
    slot.append(div);
  }
  function render(r) {
    const sum = $("r-summary");
    sum.textContent = r.summary;
    sum.classList.remove("flash"); void sum.offsetWidth; sum.classList.add("flash");
    $("r-conf").textContent = fmt(r.confidence);
    $("r-ci").textContent = `95% CI ${fmt(r.ci_low)} – ${fmt(r.ci_high)}`;
    $("g-ci").style.left = r.ci_low * 100 + "%";
    $("g-ci").style.width = (r.ci_high - r.ci_low) * 100 + "%";
    $("g-pt").style.left = r.confidence * 100 + "%";
    $("r-band").textContent = r.band;
    $("r-min").textContent = fmt(r.min_token_prob);
    $("r-ntok").textContent = r.n_tokens;
    $("r-intok").textContent = r.input_tokens + (r.truncated ? " (cut to 512)" : "");
    $("r-time").textContent = fmt(r.seconds, 2) + " s";
    const warn = $("r-warn"); warn.innerHTML = "";
    if (r.truncated) addWarn(warn, "Only the first 512 tokens were summarised.");
    if (r.unsupported && r.unsupported.length)
      addWarn(warn, `Check: ${r.unsupported.join(", ")} appear in the summary but not in the conversation.`);
    const sp = Object.entries(r.speakers || {});
    $("r-speakers").textContent = sp.length ? "Speakers mapped: " + sp.map(([t, n]) => `${n} → ${t}`).join(", ") : "";
    show("result"); state("done");
    addHistory(r);
  }
  function addWarn(box, text) { const p = document.createElement("p"); p.className = "warn"; p.textContent = text; box.append(p); }
  function addHistory(r) {
    const ol = $("history");
    if (ol.querySelector(".muted")) ol.innerHTML = "";
    const li = document.createElement("li");
    const t = document.createElement("span"); t.className = "t";
    t.textContent = new Date().toLocaleTimeString() + " · " + fmt(r.confidence) + " ·";
    li.append(t, " " + r.summary);
    ol.prepend(li);
    while (ol.children.length > 5) ol.lastChild.remove();
  }

  // ---------- prediction ----------
  async function predict(text, reference) {
    const res = await fetch("/api/summarise", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dialogue: text, reference: reference || "" }),
    });
    let data = {};
    try { data = await res.json(); } catch { data = { error: `Server error (${res.status}).` }; }
    if (!res.ok) throw new Error(data.error || `Server error (${res.status}).`);
    return data;
  }
  function startTimer() {
    const t0 = performance.now();
    const id = setInterval(() => { $("elapsed").textContent = ((performance.now() - t0) / 1000).toFixed(1); }, 100);
    return () => clearInterval(id);
  }
  async function run(text) {
    if (busy) return;
    busy = true; go.disabled = true; $("status").classList.add("busy"); $("status-text").textContent = "Model busy";
    setError(""); show("running"); state("running");
    const stop = startTimer();
    try { render(await predict(text)); }
    catch (e) { setError(e.message); show("idle"); state("error"); }
    finally {
      stop(); busy = false; go.disabled = false;
      $("status").classList.remove("busy"); $("status-text").textContent = "Model online";
    }
  }
  form.addEventListener("submit", (e) => {
    if ($("file").files.length) return;          // file uploads use the normal form post (server checks type and size)
    e.preventDefault();
    run(ta.value);
  });
  ta.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); form.requestSubmit(); }
  });
  $("clear").addEventListener("click", () => { ta.value = ""; $("file").value = ""; stats(); setError(""); show("idle"); state("idle"); ta.focus(); });
  document.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => { ta.value = b.dataset.text; stats(); ta.focus(); }));

  // ---------- dataset simulation ----------
  let stopSim = false;
  const results = [];
  function rougeClass(v) { return v >= 40 ? "r-good" : v >= 25 ? "r-mid" : "r-low"; }
  function tiles() {
    const done = results.filter(Boolean);
    $("t-done").textContent = `${done.length} / ${SAMPLES.length}`;
    $("sim-bar").style.width = (done.length / Math.max(1, SAMPLES.length)) * 100 + "%";
    if (!done.length) return;
    const mean = (k) => done.reduce((a, r) => a + r[k], 0) / done.length;
    $("t-rouge").textContent = mean("rouge_l").toFixed(1);
    $("t-conf").textContent = mean("confidence").toFixed(3);
    $("t-time").textContent = mean("seconds").toFixed(2) + " s";
  }
  function setRow(i, cls, r, err) {
    const row = $("row-" + i); row.className = cls;
    const pred = row.querySelector(".pred");
    if (cls === "running") { pred.innerHTML = '<span class="muted">generating…</span>'; return; }
    if (err) { pred.textContent = "Error: " + err; return; }
    pred.textContent = r.summary;
    row.querySelector(".c-conf").textContent = `${fmt(r.confidence)} (${fmt(r.ci_low)}–${fmt(r.ci_high)})`;
    const rc = row.querySelector(".c-rouge"); rc.textContent = fmt(r.rouge_l, 1); rc.className = "mono c-rouge " + rougeClass(r.rouge_l);
    row.querySelector(".c-time").textContent = fmt(r.seconds, 2) + " s";
  }
  $("sim-run").addEventListener("click", async () => {
    if (busy) return;
    busy = true; stopSim = false; results.length = 0;
    $("sim-run").disabled = true; $("sim-stop").disabled = false; go.disabled = true;
    $("status").classList.add("busy"); $("status-text").textContent = "Simulation running";
    SAMPLES.forEach((_, i) => { const row = $("row-" + i); row.className = "queued"; row.querySelector(".pred").innerHTML = '<span class="muted">queued</span>';
      ["c-conf", "c-rouge", "c-time"].forEach((c) => (row.querySelector("." + c).textContent = "–")); });
    tiles(); ["t-rouge", "t-conf", "t-time"].forEach((id) => ($(id).textContent = "–"));
    for (let i = 0; i < SAMPLES.length && !stopSim; i++) {
      setRow(i, "running");
      $("row-" + i).scrollIntoView({ block: "nearest", behavior: "smooth" });
      try { const r = await predict(SAMPLES[i].dialogue, SAMPLES[i].reference); results[i] = r; setRow(i, "done", r); }
      catch (e) { setRow(i, "done", null, e.message); }
      tiles();
    }
    busy = false; $("sim-run").disabled = false; $("sim-stop").disabled = true; go.disabled = false;
    $("status").classList.remove("busy"); $("status-text").textContent = "Model online";
  });
  $("sim-stop").addEventListener("click", () => { stopSim = true; $("sim-stop").disabled = true; });
  document.querySelectorAll(".load").forEach((b) => b.addEventListener("click", () => {
    ta.value = SAMPLES[+b.dataset.i].dialogue; stats();
    window.scrollTo({ top: 0, behavior: "smooth" }); ta.focus();
  }));
})();

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (value) =>
    String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  const fmt = (value, digits = 0) => {
    const n = Number(value);
    if (!Number.isFinite(n)) return "—";
    return digits ? n.toFixed(digits) : String(Math.round(n));
  };
  const pretty = (value) => String(value || "—").replaceAll("_", " ");
  const basename = (path) => String(path || "").split(/[\\/]/).pop() || "—";
  const artifact = (url) => (url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(url.split("/").pop())}</a>` : "");

  async function getJson(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  }

  function renderSummary(payload) {
    const wf = payload.workflow || {};
    const tokens = wf.tokens || {};
    const timing = wf.timing || {};
    const manifest = payload.manifest || {};
    const clips = (manifest.candidates || []).length;
    const seconds = Number(timing.prepare_sec || 0) + Number(timing.analyze_sec || 0);
    const cards = [
      ["Status", pretty(wf.status), payload.report ? "report available" : "awaiting review / analysis"],
      ["Clips", clips || "—", "human-confirmed" in wf ? "" : "review gate"],
      ["Total tokens", tokens.total_prompt ? `${fmt(tokens.total_prompt)} / ${fmt(tokens.total_completion)}` : "—", "prompt / completion"],
      ["Wall time", seconds ? `${seconds.toFixed(1)}s` : "—", `prepare ${fmt(timing.prepare_sec, 1)}s + analyze ${fmt(timing.analyze_sec, 1)}s`],
    ];
    $("summary-grid").innerHTML = cards
      .map(([label, value, hint]) => `<div class="summary-card"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div><div class="hint">${esc(hint)}</div></div>`)
      .join("");
  }

  function renderStages(payload) {
    const wf = payload.workflow || {};
    const stages = wf.stages || [];
    $("workflow-updated").textContent = wf.updated_at ? `updated ${wf.updated_at}` : "";
    if (!stages.length) {
      $("stages").innerHTML = `<p class="empty">No workflow stages recorded.</p>`;
      return;
    }
    $("stages").innerHTML = stages
      .map((stage) => {
        const metrics = stage.metrics || {};
        const metricText = Object.entries(metrics)
          .filter(([, value]) => value !== null && value !== undefined && typeof value !== "object")
          .slice(0, 4)
          .map(([key, value]) => `${pretty(key)}=${value}`)
          .join(" · ");
        return `<article class="stage" data-status="${esc(stage.status)}">
          <div class="head"><span class="name">${esc(stage.label || stage.id)}</span><span class="state">${esc(pretty(stage.status))}</span></div>
          <div class="detail">${esc(stage.detail || "")}</div>
          ${metricText ? `<div class="metric">${esc(metricText)}</div>` : ""}
        </article>`;
      })
      .join("");
  }

  function renderScores(payload) {
    const report = payload.report || {};
    const scores = report.scores || (payload.workflow || {}).scores || {};
    const cards = ["HB", "Sunnybrook", "Sydney"].map((name) => {
      const score = scores[name] || {};
      const total = score.total;
      const synk = name === "Sydney" && score.synkinesis_total !== undefined && score.synkinesis_total !== null
        ? `<div class="synk">Synkinesis (separate): ${fmt(score.synkinesis_total)}/3</div>`
        : "";
      return `<div class="score-card">
        <div class="name">${esc(name)}</div>
        <div class="value">${total === null || total === undefined ? "—" : fmt(total)}</div>
        <div class="meta">confidence: ${esc(score.confidence || report.confidence || "—")}</div>
        ${synk}
      </div>`;
    });
    $("scores").innerHTML = cards.join("");
    const consistency = report.consistency || {};
    const complete = consistency.data_completeness || {};
    const bits = [];
    if (report.confidence) bits.push(`report confidence ${report.confidence}`);
    if (complete.available_actions !== undefined) bits.push(`${complete.available_actions}/${complete.required_actions} actions`);
    if (consistency.isolated_abnormality) bits.push("isolated abnormality flagged");
    if (consistency.needs_review) bits.push("needs review");
    $("score-note").textContent = bits.join(" · ") || "decision support only";
  }

  function renderCritic(payload) {
    const items = payload.critic || (payload.precision || {}).critic_summary || [];
    $("critic-meta").textContent = items.length ? `${items.length} flagged clip(s)` : "no flagged clips";
    if (!items.length) {
      $("critic").innerHTML = `<p class="empty">No clip crossed the critic threshold. Normal-first screening stopped here; a clinician still confirms the report.</p>`;
      return;
    }
    $("critic").innerHTML = items
      .map((item) => {
        const before = item.before || {};
        const after = item.after || {};
        const movement = before.movement_0_5 !== after.movement_0_5
          ? `movement ${before.movement_0_5}→${after.movement_0_5}`
          : `movement ${after.movement_0_5 ?? "—"}`;
        const asym = before.asymmetry_0_1 !== after.asymmetry_0_1
          ? `asym ${before.asymmetry_0_1}→${after.asymmetry_0_1}`
          : "";
        const synk = before.synkinesis_0_3 !== after.synkinesis_0_3
          ? `synk ${before.synkinesis_0_3}→${after.synkinesis_0_3}`
          : "";
        const extra = [asym, synk].filter(Boolean).join(" · ");
        return `<div class="critic-item">
          <div class="row"><span class="action">${esc(pretty(item.action))}</span><span class="verdict ${esc(item.verdict)}">${esc(item.verdict)}</span></div>
          <div class="scores">${esc(movement)}${extra ? " · " + esc(extra) : ""}</div>
          <div class="reason">${esc(item.reason || "")}</div>
        </div>`;
      })
      .join("");
  }

  function renderMetrics(payload) {
    const wf = payload.workflow || {};
    const tokens = wf.tokens || {};
    const timing = wf.timing || {};
    const metrics = [
      ["Audio map prompt", tokens.audio_map_prompt, "LLM semantic aliases"],
      ["Clipping prompt", tokens.clipping_prompt, "low fps + audio map"],
      ["Analysis prompt", tokens.analysis_prompt, "face crop 448 + critic"],
      ["Total prompt", tokens.total_prompt, "clipping + analysis"],
      ["Total completion", tokens.total_completion, "JSON + critic"],
      ["Prepare", timing.prepare_sec ? `${timing.prepare_sec}s` : "—", "ASR + MediaPipe + clipping"],
      ["Analyze", timing.analyze_sec ? `${timing.analyze_sec}s` : "—", "first pass + critic + merge"],
    ];
    $("metrics").innerHTML = `<div class="metric-grid">${metrics
      .map(([label, value, hint]) => `<div class="metric"><div class="label">${esc(label)}</div><div class="value">${value === null || value === undefined || value === "" ? "—" : esc(value)}</div><div class="hint">${esc(hint)}</div></div>`)
      .join("")}</div>
      <p class="footnote">Scores are computed by fp.scales; model outputs never supply totals. Token counts are from API usage.</p>`;
  }

  function renderAnalyses(payload) {
    const analyses = payload.analyses || [];
    const body = $("analyses-body");
    if (!analyses.length) {
      body.innerHTML = `<tr><td colspan="7" class="empty">No analyses yet. Approve the manifest and run analysis.</td></tr>`;
      return;
    }
    body.innerHTML = analyses
      .map((item) => {
        const scores = item.regional_scores || {};
        const missing = item.action !== "rest" && scores.movement_0_5 === undefined;
        const observation = (item.observations || [])[0] || "";
        return `<tr class="${missing ? "missing" : ""}">
          <td><strong>${esc(pretty(item.action))}</strong></td>
          <td class="num">${item.action === "rest" ? "—" : esc(scores.movement_0_5 ?? "—")}</td>
          <td class="num">${esc(scores.asymmetry_0_1 ?? "—")}</td>
          <td class="num">${esc(scores.synkinesis_0_3 ?? "—")}</td>
          <td>${esc(pretty(item.affected_side || "—"))}</td>
          <td>${esc(item.confidence || "—")}</td>
          <td class="obs">${esc(observation)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderArtifacts(payload) {
    const links = payload.artifacts || {};
    const items = [
      ["Report (Markdown)", links.report_md],
      ["Report (JSON)", links.report_json],
      ["Analyses", links.analyses],
      ["Critic summary", links.critic],
      ["Cross-check", links.cross_check],
      ["Model inputs", links.model_inputs],
    ].filter(([, url]) => url);
    $("artifacts").innerHTML = items.length
      ? items.map(([label, url]) => `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(label)}</a>`).join("")
      : `<p class="empty">No artifacts linked for this run.</p>`;
  }

  function selectRun(runId, push = true) {
    $("run-select").value = runId;
    if (push) {
      const url = new URL(window.location.href);
      url.searchParams.set("run", runId);
      window.history.replaceState({}, "", url);
    }
    loadRun(runId);
  }

  async function loadRun(runId) {
    $("run-status").textContent = "loading";
    $("run-status").dataset.status = "";
    try {
      const payload = await getJson(`/api/agent/run?run=${encodeURIComponent(runId)}`);
      const wf = payload.workflow || {};
      $("run-status").textContent = pretty(wf.status);
      $("run-status").dataset.status = wf.status || "";
      $("video-label").textContent = basename((payload.manifest || {}).video || wf.video || "");
      if (payload.review_url) $("review-link").href = payload.review_url;
      renderSummary(payload);
      renderStages(payload);
      renderScores(payload);
      renderCritic(payload);
      renderMetrics(payload);
      renderAnalyses(payload);
      renderArtifacts(payload);
    } catch (error) {
      $("run-status").textContent = "error";
      $("stages").innerHTML = `<p class="empty">Could not load run: ${esc(error.message)}</p>`;
      $("scores").innerHTML = "";
      $("critic").innerHTML = "";
      $("metrics").innerHTML = "";
      $("analyses-body").innerHTML = "";
      $("artifacts").innerHTML = "";
    }
  }

  async function refresh() {
    try {
      const data = await getJson("/api/agent/runs");
      const runs = data.runs || [];
      const select = $("run-select");
      if (!runs.length) {
        select.innerHTML = `<option value="">no runs</option>`;
        $("stages").innerHTML = `<p class="empty">No agent runs found under outputs/agent yet.</p>`;
        return;
      }
      select.innerHTML = runs
        .map((run) => `<option value="${esc(run.run_id)}">${esc(run.run_id)} · ${esc(pretty(run.status))} · ${run.candidates} clip(s)</option>`)
        .join("");
      const wanted = new URLSearchParams(window.location.search).get("run");
      const selected = runs.some((run) => run.run_id === wanted) ? wanted : runs[0].run_id;
      select.value = selected;
      await loadRun(selected);
    } catch (error) {
      $("stages").innerHTML = `<p class="empty">Could not list runs: ${esc(error.message)}</p>`;
    }
  }

  $("run-select").addEventListener("change", (event) => selectRun(event.target.value));
  refresh();
})();

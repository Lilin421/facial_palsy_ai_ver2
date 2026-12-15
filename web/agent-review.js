/* Human review gate for the facial-palsy agent. No frameworks. */
(() => {
  "use strict";

  const ACTIONS = [
    "rest",
    "raise_eyebrows",
    "gentle_eye_closure",
    "forced_eye_closure",
    "repeated_blinking",
    "gentle_smile",
    "big_smile",
    "puff_cheeks",
    "nose_wrinkle",
    "raise_upper_lip",
    "depress_lower_lip",
    "platysma",
    "lip_pucker",
  ];

  const state = {
    manifests: [],
    manifest: null,
    selectedId: null,
  };

  const el = (id) => document.getElementById(id);
  const display = (value) => String(value || "").replaceAll("_", " ");
  const fmt = (value) => (Number.isFinite(Number(value)) ? Number(value).toFixed(2) : "—");
  const provenanceText = (candidate) => {
    const p = candidate.provenance || {};
    const parts = [];
    if (p.audio) parts.push("audio");
    if (p.mediapipe) parts.push("mediapipe");
    if (p.qwen) parts.push("qwen");
    if (p.manual) parts.push("manual");
    return parts.length ? parts.join(" + ") : candidate.source || "—";
  };

  async function api(url, options) {
    const response = await fetch(url, options);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
    return body;
  }

  function toast(message) {
    el("toast").textContent = message;
    window.clearTimeout(toast.timer);
    toast.timer = window.setTimeout(() => { el("toast").textContent = ""; }, 5000);
  }

  function populateActions() {
    const select = el("action-select");
    select.innerHTML = "";
    for (const action of ACTIONS) {
      const option = document.createElement("option");
      option.value = action;
      option.textContent = display(action);
      select.append(option);
    }
  }

  function currentCandidate() {
    if (!state.manifest) return null;
    return state.manifest.candidates.find((c) => c.candidate_id === state.selectedId) || null;
  }

  function renderRunPicker() {
    const select = el("manifest-select");
    select.innerHTML = "";
    if (!state.manifests.length) {
      const option = document.createElement("option");
      option.textContent = "no runs found";
      select.append(option);
      select.disabled = true;
      return;
    }
    select.disabled = false;
    for (const run of state.manifests) {
      const option = document.createElement("option");
      option.value = run.manifest_path;
      option.textContent = `${run.video_id} · ${run.candidates} clips · ${run.status}`;
      if (state.manifest && run.manifest_path === state.manifest.manifest_path) {
        option.selected = true;
      }
      select.append(option);
    }
  }

  function renderCandidates() {
    const list = el("candidate-list");
    list.innerHTML = "";
    if (!state.manifest) return;
    el("candidate-count").textContent = String(state.manifest.candidates.length);
    el("empty-note").hidden = state.manifest.candidates.length !== 0;

    for (const candidate of state.manifest.candidates) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "candidate";
      button.dataset.review = candidate.review_status;
      button.dataset.id = candidate.candidate_id;
      if (candidate.candidate_id === state.selectedId) {
        button.setAttribute("aria-current", "true");
      }
      button.innerHTML = `
        <span class="action">${display(candidate.action)}</span>
        <span class="state">${candidate.review_status}</span>
        <span class="time">${fmt(candidate.start_sec)}–${fmt(candidate.end_sec)} s</span>
        <span class="meta">${provenanceText(candidate)} · conf ${fmt(candidate.confidence)}</span>
      `;
      button.addEventListener("click", () => selectCandidate(candidate.candidate_id));
      item.append(button);
      list.append(item);
    }
  }

  function selectCandidate(candidateId) {
    state.selectedId = candidateId;
    renderCandidates();
    renderStage();
  }

  function renderStage() {
    const candidate = currentCandidate();
    const player = el("player");
    const frame = document.querySelector(".video-frame");
    if (!candidate) {
      player.removeAttribute("src");
      player.load();
      frame.classList.remove("has-video");
      el("stage-id").textContent = "—";
      el("window").textContent = "—";
      el("source").textContent = "—";
      el("confidence").textContent = "—";
      el("review-status").textContent = "—";
      el("provenance").textContent = "—";
      el("notes").textContent = "";
      el("keyframes").innerHTML = "";
      return;
    }

    el("stage-id").textContent = candidate.candidate_id;
    el("window").textContent = `${fmt(candidate.start_sec)}–${fmt(candidate.end_sec)} s`;
    el("source").textContent = candidate.source;
    el("confidence").textContent = fmt(candidate.confidence);
    el("review-status").textContent = candidate.review_status;
    el("provenance").textContent = provenanceText(candidate);
    el("notes").textContent = candidate.notes || "";
    el("editor-id").textContent = candidate.candidate_id;
    el("action-select").value = candidate.action;
    el("start-input").value = candidate.start_sec;
    el("end-input").value = candidate.end_sec;
    el("notes-input").value = candidate.notes || "";

    if (candidate.clip_url) {
      player.src = candidate.clip_url;
      frame.classList.add("has-video");
      player.load();
    } else {
      player.removeAttribute("src");
      player.load();
      frame.classList.remove("has-video");
    }

    const keyframes = el("keyframes");
    keyframes.innerHTML = "";
    for (const url of candidate.keyframe_urls || []) {
      const img = document.createElement("img");
      img.src = url;
      img.alt = `${display(candidate.action)} keyframe`;
      img.loading = "lazy";
      keyframes.append(img);
    }
  }

  function renderManifest() {
    if (!state.manifest) return;
    const runId = String(state.manifest.manifest_path || "").split("/").slice(-2)[0] || "";
    if (runId && el("flow-link")) el("flow-link").href = `agent-flow.html?run=${encodeURIComponent(runId)}`;
    el("run-status").textContent = state.manifest.status;
    el("run-status").className = "pill";
    el("analyze-command").textContent =
      `python -m fp.agent analyze --manifest ${state.manifest.manifest_path} --vlm mock`;
    if (!state.selectedId && state.manifest.candidates.length) {
      state.selectedId = state.manifest.candidates[0].candidate_id;
    }
    renderCandidates();
    renderStage();
  }

  async function loadManifest(manifestPath) {
    state.manifest = await api(`/api/agent/manifest?path=${encodeURIComponent(manifestPath)}`);
    state.selectedId = null;
    renderRunPicker();
    renderManifest();
  }

  async function refresh() {
    state.manifests = (await api("/api/agent/manifests")).manifests || [];
    renderRunPicker();
    if (!state.manifests.length) {
      state.manifest = null;
      renderCandidates();
      renderStage();
      return;
    }
    const wanted = new URLSearchParams(window.location.search).get("run");
    const selected =
      (wanted && state.manifests.some((run) => run.manifest_path === wanted) && wanted) ||
      el("manifest-select").value ||
      state.manifests[0].manifest_path;
    el("manifest-select").value = selected;
    await loadManifest(selected);
  }

  async function postReview(action, extra = {}) {
    if (!state.manifest) throw new Error("load a run first");
    const body = {
      action,
      manifest_path: state.manifest.manifest_path,
      ...extra,
    };
    const updated = await api("/api/agent/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.manifest = updated;
    renderManifest();
    toast(`${action} saved`);
  }

  function bind() {
    el("manifest-select").addEventListener("change", (event) => {
      loadManifest(event.target.value).catch((error) => toast(error.message));
    });

    el("edit-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const candidate = currentCandidate();
      if (!candidate) return;
      try {
        await postReview("edit", {
          candidate_id: candidate.candidate_id,
          label: el("action-select").value,
          start_sec: Number(el("start-input").value),
          end_sec: Number(el("end-input").value),
          notes: el("notes-input").value,
        });
      } catch (error) {
        toast(error.message);
      }
    });

    el("reject-btn").addEventListener("click", async () => {
      const candidate = currentCandidate();
      if (!candidate) return;
      try {
        await postReview("reject", {
          candidate_id: candidate.candidate_id,
          notes: el("notes-input").value || "rejected in review UI",
        });
      } catch (error) {
        toast(error.message);
      }
    });

    el("approve-btn").addEventListener("click", async () => {
      const reviewer = el("reviewer-input").value.trim();
      if (!reviewer) {
        toast("enter a reviewer name before approving");
        el("reviewer-input").focus();
        return;
      }
      try {
        await postReview("approve", { reviewer });
      } catch (error) {
        toast(error.message);
      }
    });

    document.addEventListener("keydown", (event) => {
      const tag = (event.target && event.target.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
      if (!state.manifest || !state.manifest.candidates.length) return;
      const ids = state.manifest.candidates.map((c) => c.candidate_id);
      const index = Math.max(0, ids.indexOf(state.selectedId));
      if (event.key === "ArrowDown") {
        event.preventDefault();
        selectCandidate(ids[Math.min(ids.length - 1, index + 1)]);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        selectCandidate(ids[Math.max(0, index - 1)]);
      } else if (event.key.toLowerCase() === "r") {
        event.preventDefault();
        el("reject-btn").click();
      }
    });
  }

  populateActions();
  bind();
  refresh().catch((error) => {
    toast(error.message);
    el("run-status").textContent = "error";
  });
})();

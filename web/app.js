'use strict';

/* ==========================================================================
   Facial nerve function — review station (static, no dependencies)
   Data: fetched from data/cases.json (full CaseResult per case).
   Every rendered value comes from that JSON. Nothing is invented: absent GT,
   absent measurements and absent captured expressions are labelled as such.
   ========================================================================== */

(function () {
  const STATE_LABELS = [
    'rest',
    'raise_eyebrows',
    'gentle_eye_closure',
    'forced_eye_closure',
    'repeated_blinking',
    'gentle_smile',
    'big_smile',
    'puff_cheeks',
    'nose_wrinkle',
    'raise_upper_lip',
    'depress_lower_lip',
    'platysma',
    'lip_pucker'
  ];

  const STATE_TITLES = {
    rest: 'Rest',
    raise_eyebrows: 'Raise eyebrows',
    gentle_eye_closure: 'Gentle eye closure',
    forced_eye_closure: 'Forced eye closure',
    repeated_blinking: 'Repeated blinking',
    gentle_smile: 'Gentle smile',
    big_smile: 'Big smile',
    puff_cheeks: 'Puff cheeks',
    nose_wrinkle: 'Nose wrinkle',
    raise_upper_lip: 'Raise upper lip',
    depress_lower_lip: 'Depress lower lip',
    platysma: 'Platysma',
    lip_pucker: 'Lip pucker'
  };

  /* segment label -> facial regions used for the locator plate */
  const STATE_REGIONS = {
    rest: ['temporal', 'zygomatic', 'buccal', 'marginal_mandibular', 'cervical'],
    raise_eyebrows: ['temporal'],
    gentle_eye_closure: ['zygomatic'],
    forced_eye_closure: ['zygomatic'],
    repeated_blinking: ['zygomatic'],
    gentle_smile: ['buccal', 'marginal_mandibular'],
    big_smile: ['buccal', 'marginal_mandibular'],
    puff_cheeks: ['buccal'],
    nose_wrinkle: ['buccal'],
    raise_upper_lip: ['buccal', 'marginal_mandibular'],
    depress_lower_lip: ['marginal_mandibular'],
    platysma: ['cervical'],
    lip_pucker: ['marginal_mandibular']
  };

  const REGION_TITLES = {
    temporal: 'temporal',
    zygomatic: 'zygomatic',
    buccal: 'buccal',
    marginal_mandibular: 'marginal mandibular',
    cervical: 'cervical'
  };

  /* item -> state labels whose segments provide the evidence timing
     (mirrors src/fp/vlm/client.py _ITEM_LABELS). */
  const ITEM_EVIDENCE_LABELS = {
    'hb.rest_symmetry': ['rest'],
    'hb.voluntary_motion': ['raise_eyebrows', 'forced_eye_closure', 'big_smile', 'puff_cheeks', 'lip_pucker'],
    'hb.synkinesis': ['repeated_blinking', 'big_smile', 'lip_pucker'],
    'sb.rest_eye': ['rest'],
    'sb.rest_cheek': ['rest'],
    'sb.rest_mouth': ['rest'],
    'sb.vol_forehead': ['raise_eyebrows'],
    'sb.vol_eye_closure': ['gentle_eye_closure', 'forced_eye_closure'],
    'sb.vol_smile': ['big_smile'],
    'sb.vol_snarl': ['raise_upper_lip', 'nose_wrinkle'],
    'sb.vol_lip_pucker': ['lip_pucker'],
    'sb.synk_forehead': ['raise_eyebrows'],
    'sb.synk_eye_closure': ['gentle_eye_closure', 'forced_eye_closure'],
    'sb.synk_smile': ['big_smile'],
    'sb.synk_snarl': ['raise_upper_lip', 'nose_wrinkle'],
    'sb.synk_lip_pucker': ['lip_pucker'],
    'syd.temporal': ['raise_eyebrows'],
    'syd.zygomatic': ['gentle_eye_closure', 'forced_eye_closure'],
    'syd.buccal': ['big_smile', 'puff_cheeks', 'nose_wrinkle'],
    'syd.marginal_mandibular': ['depress_lower_lip'],
    'syd.cervical': ['platysma'],
    'syd.synkinesis': ['repeated_blinking', 'lip_pucker']
  };

  /* display metadata; max values come from src/fp/scales/items.py ITEM_RANGES */
  const ITEM_META = {
    'hb.grade': { label: 'Grade', scale: 'HB', roman: true, regions: ['all'] },
    'hb.rest_symmetry': { label: 'Resting symmetry', scale: 'HB', regions: ['all'] },
    'hb.voluntary_motion': { label: 'Voluntary movement', scale: 'HB', regions: ['all'] },
    'hb.synkinesis': { label: 'Synkinesis', scale: 'HB', synk: true, regions: ['zygomatic', 'marginal_mandibular'] },

    'sb.rest_eye': { label: 'Resting eye', scale: 'Sunnybrook', max: 2, regions: ['zygomatic'] },
    'sb.rest_cheek': { label: 'Resting cheek', scale: 'Sunnybrook', max: 2, regions: ['buccal'] },
    'sb.rest_mouth': { label: 'Resting mouth', scale: 'Sunnybrook', max: 2, regions: ['marginal_mandibular'] },
    'sb.vol_forehead': { label: 'Forehead', scale: 'Sunnybrook', max: 5, regions: ['temporal'] },
    'sb.vol_eye_closure': { label: 'Eye closure', scale: 'Sunnybrook', max: 5, regions: ['zygomatic'] },
    'sb.vol_smile': { label: 'Smile', scale: 'Sunnybrook', max: 5, regions: ['buccal', 'marginal_mandibular'] },
    'sb.vol_snarl': { label: 'Snarl', scale: 'Sunnybrook', max: 5, regions: ['buccal'] },
    'sb.vol_lip_pucker': { label: 'Lip pucker', scale: 'Sunnybrook', max: 5, regions: ['marginal_mandibular'] },
    'sb.synk_forehead': { label: 'Forehead', scale: 'Sunnybrook', max: 3, synk: true, regions: ['temporal'] },
    'sb.synk_eye_closure': { label: 'Eye closure', scale: 'Sunnybrook', max: 3, synk: true, regions: ['zygomatic'] },
    'sb.synk_smile': { label: 'Smile', scale: 'Sunnybrook', max: 3, synk: true, regions: ['buccal', 'marginal_mandibular'] },
    'sb.synk_snarl': { label: 'Snarl', scale: 'Sunnybrook', max: 3, synk: true, regions: ['buccal'] },
    'sb.synk_lip_pucker': { label: 'Lip pucker', scale: 'Sunnybrook', max: 3, synk: true, regions: ['marginal_mandibular'] },

    'syd.temporal': { label: 'Temporal', scale: 'Sydney', max: 3, regions: ['temporal'] },
    'syd.zygomatic': { label: 'Zygomatic', scale: 'Sydney', max: 3, regions: ['zygomatic'] },
    'syd.buccal': { label: 'Buccal', scale: 'Sydney', max: 3, regions: ['buccal'] },
    'syd.marginal_mandibular': { label: 'Marginal mandibular', scale: 'Sydney', max: 3, regions: ['marginal_mandibular'] },
    'syd.cervical': { label: 'Cervical', scale: 'Sydney', max: 3, regions: ['cervical'] },
    'syd.synkinesis': { label: 'Synkinesis', scale: 'Sydney', max: 3, synk: true, regions: ['zygomatic', 'marginal_mandibular'] },

    'sb.composite': { label: 'Composite', scale: 'Sunnybrook', derived: true },
    'syd.movement_total': { label: 'Movement total', scale: 'Sydney', derived: true }
  };

  const SCALE_GROUPS = {
    HB: [{ items: ['hb.grade', 'hb.rest_symmetry', 'hb.voluntary_motion', 'hb.synkinesis'] }],
    Sunnybrook: [
      { title: 'Resting symmetry', range: 'composite 0–20', items: ['sb.rest_eye', 'sb.rest_cheek', 'sb.rest_mouth'] },
      { title: 'Voluntary movement', range: '0–100 · each 1–5', items: ['sb.vol_forehead', 'sb.vol_eye_closure', 'sb.vol_smile', 'sb.vol_snarl', 'sb.vol_lip_pucker'] },
      { title: 'Synkinesis', range: '0–15 · each 0–3', items: ['sb.synk_forehead', 'sb.synk_eye_closure', 'sb.synk_smile', 'sb.synk_snarl', 'sb.synk_lip_pucker'] }
    ],
    Sydney: [
      { title: 'Regional movement', range: 'five branches · 0–15', items: ['syd.temporal', 'syd.zygomatic', 'syd.buccal', 'syd.marginal_mandibular', 'syd.cervical'] }
    ]
  };

  const SCALE_INFO = {
    HB: { title: 'House–Brackmann', range: 'Grade I–VI · higher is worse', unit: 'grade' },
    Sunnybrook: { title: 'Sunnybrook', range: 'Composite 0–100 · higher is better', unit: '/ 100' },
    Sydney: {
      title: 'Sydney',
      range: 'Regional movement 0–15 · higher is better. Synkinesis 0–3 kept separate, higher is worse.',
      unit: '/ 15 movement'
    }
  };

  const SCALE_KEYS = ['HB', 'Sunnybrook', 'Sydney'];

  /* ------------------------------------------------------------------ dom -- */
  const dom = {};

  /* --------------------------------------------------------------- state -- */
  const state = {
    data: null,
    caseIndex: 0,
    segmentId: null,
    itemId: null,
    evidenceId: null,
    itemFallback: false
  };

  /* ------------------------------------------------------------- helpers -- */
  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === 'class') node.className = value;
        else if (key === 'text') node.textContent = value;
        else if (key === 'html') node.innerHTML = value;
        else if (key === 'dataset') Object.assign(node.dataset, value);
        else if (key === 'style') node.style.cssText = value;
        else node.setAttribute(key, value === true ? '' : String(value));
      }
    }
    for (const child of children.flat(Infinity)) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtNum(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
    const num = Number(value);
    return Number.isInteger(num) ? String(num) : String(Math.round(num * 100) / 100);
  }

  function pad2(num) {
    return String(num).padStart(2, '0');
  }

  function fmtTime(seconds) {
    if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return '—';
    const sec = Number(seconds);
    const whole = Math.floor(sec);
    const tenths = Math.floor(Math.round((sec - whole) * 10));
    return `${pad2(Math.floor(whole / 60))}:${pad2(whole % 60)}.${tenths}`;
  }

  function fmtRange(start, end) {
    return `${fmtTime(start)} – ${fmtTime(end)}`;
  }

  function roman(value) {
    const table = ['', 'I', 'II', 'III', 'IV', 'V', 'VI'];
    const idx = Math.round(Number(value));
    return table[idx] || fmtNum(value);
  }

  function prettyLabel(value) {
    return String(value).replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function normaliseAssetPath(path) {
    if (!path) return '';
    const slashed = String(path).replace(/\\/g, '/');
    return slashed.startsWith('/') ? slashed : '/' + slashed;
  }

  function confidenceDot(conf) {
    const level = ['high', 'moderate', 'low'].includes(conf) ? conf : 'unknown';
    return h('span', {
      class: `conf-dot conf-${level}`,
      role: 'img',
      'aria-label': `confidence ${level}`
    });
  }

  function entry() {
    return state.data.cases[state.caseIndex];
  }

  function caseData() {
    return entry().case || {};
  }

  function metaOf() {
    return caseData().meta || {};
  }

  function allSegments() {
    return Array.isArray(caseData().segments) ? caseData().segments : [];
  }

  function allEvidence() {
    return Array.isArray(caseData().evidence) ? caseData().evidence : [];
  }

  function evidenceForSegment(segmentId) {
    return allEvidence().filter((ev) => ev.segment_id === segmentId);
  }

  function segmentsForLabel(label) {
    return allSegments().filter((seg) => seg.label === label);
  }

  function currentSegment() {
    return allSegments().find((seg) => seg.segment_id === state.segmentId) || null;
  }

  function selectedEvidence() {
    const list = allEvidence();
    const direct = list.find((ev) => ev.evidence_id === state.evidenceId);
    if (direct) return direct;
    const seg = currentSegment();
    if (!seg) return null;
    const segmentEvidence = evidenceForSegment(seg.segment_id);
    return segmentEvidence[0] || null;
  }

  function scoreFor(scale) {
    const scores = Array.isArray(caseData().scores) ? caseData().scores : [];
    return scores.find((s) => s.scale === scale) || null;
  }

  function scoreItem(itemId) {
    for (const score of Array.isArray(caseData().scores) ? caseData().scores : []) {
      const found = (score.items || []).find((item) => item.item_id === itemId);
      if (found) return found;
    }
    return null;
  }

  function itemMeta(itemId) {
    return ITEM_META[itemId] || {
      label: prettyLabel(String(itemId).split('.').slice(1).join('.') || itemId),
      scale: null
    };
  }

  function gtMap() {
    const map = new Map();
    for (const row of Array.isArray(caseData().gt_comparisons) ? caseData().gt_comparisons : []) {
      map.set(row.item_id, row);
    }
    return map;
  }

  function stateTitle(label) {
    return STATE_TITLES[label] || prettyLabel(label || 'unknown');
  }

  function itemValueText(item, meta) {
    if (!item || item.missing || item.value === null || item.value === undefined) return 'missing';
    if (meta.roman) return roman(item.value);
    return fmtNum(item.value);
  }

  /* --------------------------------------------------------------- boot -- */
  async function boot() {
    cacheDom();
    bindActions();
    try {
      const response = await fetch('data/cases.json', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status} for data/cases.json`);
      state.data = await response.json();
      if (!state.data || !Array.isArray(state.data.cases) || !state.data.cases.length) {
        throw new Error('data/cases.json contains no cases');
      }
      buildCaseSwitch();
      applyHash(true);
      if (!currentSegment() && allSegments().length) state.segmentId = allSegments()[0].segment_id;
      if (!state.evidenceId) state.evidenceId = firstEvidenceId(state.segmentId);
      syncHash();
      dom.app.dataset.state = 'ready';
      render();
    } catch (error) {
      showFatal(error);
    }
  }

  function cacheDom() {
    dom.app = document.getElementById('app');
    dom.caseSwitch = document.getElementById('case-switch');
    dom.specimenLine = document.getElementById('specimen-line');
    dom.qc = document.getElementById('qc');
    dom.qcSummary = document.getElementById('qc-summary');
    dom.qcPanel = document.getElementById('qc-panel');
    dom.qcPrint = document.getElementById('qc-print');
    dom.metaModel = document.getElementById('meta-model');
    dom.metaPrompt = document.getElementById('meta-prompt');
    dom.metaCreated = document.getElementById('meta-created');
    dom.railNote = document.getElementById('rail-note');
    dom.clockDuration = document.getElementById('clock-duration');
    dom.clockTrack = document.getElementById('clock-track');
    dom.clockCaption = document.getElementById('clock-caption');
    dom.stateRun = document.getElementById('state-run');
    dom.stageTitle = document.getElementById('stage-title');
    dom.stageMeta = document.getElementById('stage-meta');
    dom.facePlate = document.getElementById('face-plate');
    dom.zoneLabel = document.getElementById('plate-zone-label');
    dom.readoutTime = document.getElementById('readout-time');
    dom.readoutCaption = document.getElementById('readout-caption');
    dom.readoutList = document.getElementById('readout-list');
    dom.keyframeFrame = document.getElementById('keyframe-frame');
    dom.keyframeCaption = document.getElementById('keyframe-caption');
    dom.whyTitle = document.getElementById('why-title');
    dom.whyContext = document.getElementById('why-context');
    dom.whyText = document.getElementById('why-text');
    dom.whyMeta = document.getElementById('why-meta');
    dom.gtStatus = document.getElementById('gt-status');
    dom.scales = document.getElementById('scales');
    dom.scalesNote = document.getElementById('scales-note');
    dom.fatal = document.getElementById('fatal');
    dom.fatalDetail = document.getElementById('fatal-detail');
    dom.printFooter = document.getElementById('print-footer');
  }

  function bindActions() {
    document.getElementById('btn-print').addEventListener('click', () => window.print());
    document.getElementById('btn-export').addEventListener('click', exportCurrent);

    dom.caseSwitch.addEventListener('click', (event) => {
      const button = event.target.closest('button[data-case-index]');
      if (!button) return;
      selectCase(Number(button.dataset.caseIndex));
    });

    dom.stateRun.addEventListener('click', (event) => {
      const chip = event.target.closest('button[data-segment-id]');
      if (!chip) return;
      selectSegment(chip.dataset.segmentId);
    });

    dom.clockTrack.addEventListener('click', (event) => {
      const block = event.target.closest('button[data-segment-id]');
      if (block) selectSegment(block.dataset.segmentId);
    });

    dom.scales.addEventListener('click', (event) => {
      const row = event.target.closest('button[data-item-id]');
      if (!row) return;
      selectItem(row.dataset.itemId);
    });

    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('hashchange', () => {
      applyHash(false);
      render();
    });
    window.addEventListener('error', (event) => {
      showFatal(event.error || new Error(event.message || 'Unknown script error'));
    });
    window.addEventListener('unhandledrejection', (event) => {
      showFatal(event.reason instanceof Error ? event.reason : new Error(String(event.reason)));
    });
  }

  /* ------------------------------------------------------------ selection -- */
  function defaultSegmentForCase() {
    const segments = allSegments();
    return segments.length ? segments[0].segment_id : null;
  }

  function selectCase(index) {
    if (!state.data || !state.data.cases[index]) return;
    state.caseIndex = index;
    state.itemId = null;
    state.itemFallback = false;
    state.segmentId = defaultSegmentForCase();
    state.evidenceId = firstEvidenceId(state.segmentId);
    syncHash();
    render();
  }

  function selectSegment(segmentId) {
    const segment = allSegments().find((seg) => seg.segment_id === segmentId);
    if (!segment) return;
    state.segmentId = segmentId;
    state.itemId = null;
    state.itemFallback = false;
    state.evidenceId = firstEvidenceId(segmentId);
    syncHash();
    render();
  }

  function selectItem(itemId) {
    if (!itemMeta(itemId)) return;
    const item = scoreItem(itemId);
    let segment = null;
    let evidence = null;
    let fallback = false;

    /* 1. explicit per-item evidence ids (FR-08) */
    for (const evidenceId of (item && item.evidence_ids) || []) {
      const found = allEvidence().find((ev) => ev.evidence_id === evidenceId);
      if (found) {
        evidence = found;
        segment = allSegments().find((seg) => seg.segment_id === found.segment_id) || null;
        break;
      }
    }

    /* 2. item -> canonical state labels -> captured segment */
    if (!segment) {
      const labels = ITEM_EVIDENCE_LABELS[itemId] || [];
      const candidates = labels.flatMap((label) => segmentsForLabel(label));
      if (candidates.length) {
        segment = candidates[0];
        evidence = evidenceForSegment(segment.segment_id)[0] || null;
      }
    }

    /* 3. no matching segment captured in this run: stay on current segment,
          but say so instead of pretending the evidence is item-specific. */
    if (!segment) {
      segment = currentSegment();
      evidence = segment ? evidenceForSegment(segment.segment_id)[0] || null : null;
      fallback = Boolean(segment);
    }

    state.itemId = itemId;
    state.itemFallback = fallback;
    if (segment) state.segmentId = segment.segment_id;
    state.evidenceId = evidence ? evidence.evidence_id : firstEvidenceId(state.segmentId);
    syncHash();
    render();
  }

  function clearItem() {
    if (!state.itemId) return;
    state.itemId = null;
    state.itemFallback = false;
    syncHash();
    render();
  }

  function firstEvidenceId(segmentId) {
    const list = evidenceForSegment(segmentId);
    return list.length ? list[0].evidence_id : null;
  }

  function syncHash() {
    const caseId = entry().id;
    let hash = `#${caseId}`;
    if (state.itemId) hash += `/${state.itemId}`;
    else if (state.segmentId) hash += `/seg:${state.segmentId}`;
    if (window.history && window.history.replaceState) {
      window.history.replaceState(null, '', hash);
    }
  }

  function applyHash(initial) {
    const raw = decodeURIComponent(window.location.hash.replace(/^#/, '')).trim();
    if (!raw) return;
    const [caseId, target] = raw.split('/');
    const index = state.data.cases.findIndex((item) => item.id === caseId);
    if (index < 0) return;

    const caseChanged = index !== state.caseIndex || initial;
    state.caseIndex = index;
    if (caseChanged) {
      state.segmentId = defaultSegmentForCase();
      state.itemId = null;
      state.itemFallback = false;
      state.evidenceId = firstEvidenceId(state.segmentId);
    }
    if (target && target.startsWith('seg:')) {
      const segmentId = target.slice(4);
      if (allSegments().some((seg) => seg.segment_id === segmentId)) selectSegment(segmentId);
    } else if (target && ITEM_META[target]) {
      selectItem(target);
    }
  }

  /* -------------------------------------------------------------- header -- */
  function buildCaseSwitch() {
    clear(dom.caseSwitch);
    state.data.cases.forEach((item, index) => {
      const button = h('button', {
        type: 'button',
        'data-case-index': String(index),
        'aria-pressed': index === state.caseIndex ? 'true' : 'false',
        title: item.scenario
      }, item.label);
      dom.caseSwitch.append(button);
    });
  }

  function renderHeader() {
    const meta = metaOf();
    const entryData = entry();
    const duration = Number(meta.duration_sec);
    const dimensions = meta.width && meta.height ? `${meta.width}×${meta.height}` : 'resolution unknown';
    const audio = meta.has_audio ? 'audio present' : 'no audio';
    const side = meta.affected_side ? `side ${meta.affected_side}` : 'side unknown';
    dom.specimenLine.textContent = [
      meta.video_id || 'unknown video',
      `${fmtNum(duration)} s`,
      `${fmtNum(meta.fps)} fps`,
      dimensions,
      audio,
      side
    ].join(' · ');

    Array.from(dom.caseSwitch.children).forEach((button, index) => {
      button.setAttribute('aria-pressed', index === state.caseIndex ? 'true' : 'false');
    });

    const created = String(caseData().created_at || '');
    const stamp = created.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/);
    dom.metaModel.textContent = caseData().model_version || '—';
    dom.metaPrompt.textContent = caseData().prompt_version || '—';
    dom.metaCreated.textContent = stamp ? `${stamp[1]} ${stamp[2]} UTC` : (created || '—');

    renderQc();
    document.title = `Facial nerve function — ${entryData.label} · ${meta.video_id || 'case'}`;
  }

  function renderQc() {
    const qc = caseData().qc || {};
    const status = qc.status || 'unknown';
    const issues = Array.isArray(qc.issues) ? qc.issues : [];
    dom.qc.dataset.status = status;
    dom.qcSummary.textContent = issues.length ? `${status} · ${issues.length} issues` : status;

    clear(dom.qcPanel);
    dom.qcPanel.append(
      h('h3', null, 'Quality control'),
      h('p', { class: 'qc-status-line' }, `status ${status} · ${issues.length} issue${issues.length === 1 ? '' : 's'}`),
      issues.length
        ? h('ul', null, issues.map((issue) => h('li', null, String(issue).replace(/_/g, ' '))))
        : h('p', { class: 'qc-status-line' }, 'No issues recorded.'),
      buildQcMetrics(qc.metrics || {})
    );

    const issueText = issues.length
      ? issues.map((issue) => String(issue).replace(/_/g, ' ')).join(', ')
      : 'no issues recorded';
    dom.qcPrint.textContent = `QC ${status} — ${issueText}.`;
  }

  function buildQcMetrics(metrics) {
    const pick = [
      ['duration_sec', 'duration (s)', 2],
      ['fps', 'fps', 2],
      ['face_frames_fraction', 'face frames', 2],
      ['brightness', 'brightness', 1],
      ['blur_score', 'blur score', 1],
      ['has_audio', 'audio', 0]
    ];
    const grid = h('div', { class: 'qc-metrics' });
    for (const [key, label, digits] of pick) {
      if (metrics[key] === undefined || metrics[key] === null) continue;
      grid.append(h('span', null, label), h('span', null, Number(metrics[key]).toFixed(digits)));
    }
    return grid;
  }

  /* ---------------------------------------------------------------- rail -- */
  function renderRail() {
    const segments = allSegments();
    const capturedLabels = new Set(segments.map((seg) => seg.label));
    const capturedCount = STATE_LABELS.filter((label) => capturedLabels.has(label)).length;
    const expressionAttempts = segments.filter((seg) => seg.label !== 'rest').length;
    dom.railNote.textContent = `${capturedCount} / ${STATE_LABELS.length} states · ${expressionAttempts} expression attempt${expressionAttempts === 1 ? '' : 's'}`;

    renderClock(segments);
    renderStateRun(segments);
  }

  function renderClock(segments) {
    const duration = Number(metaOf().duration_sec) || 0;
    clear(dom.clockTrack);
    dom.clockDuration.textContent = `${fmtNum(duration)} s`;

    if (duration > 0) {
      const step = duration <= 20 ? 1 : duration <= 60 ? 5 : 10;
      for (let t = 0; t <= duration + 0.001; t += step) {
        const left = Math.min(100, (t / duration) * 100);
        dom.clockTrack.append(h('span', {
          class: `clock-tick${Number.isInteger(t / step) ? ' major' : ''}`,
          style: `left:${left}%;`
        }));
      }
    }

    for (const segment of segments) {
      const left = duration ? (Number(segment.start_sec) / duration) * 100 : 0;
      const width = duration ? ((Number(segment.end_sec) - Number(segment.start_sec)) / duration) * 100 : 100;
      const selected = segment.segment_id === state.segmentId;
      const block = h('button', {
        type: 'button',
        class: 'clock-seg',
        'data-segment-id': segment.segment_id,
        'aria-pressed': selected ? 'true' : 'false',
        'aria-label': `${stateTitle(segment.label)} segment ${fmtRange(segment.start_sec, segment.end_sec)}`,
        style: `left:${left}%;width:${Math.max(width, 1.5)}%;`
      });
      if (width > 16) {
        block.append(h('span', { class: 'clock-seg-label' }, `${stateTitle(segment.label)} a${Number(segment.attempt_index || 0) + 1}`));
      }
      dom.clockTrack.append(block);
    }

    const evidence = selectedEvidence();
    const cursorTime = evidence ? Number(evidence.time_sec) : (currentSegment() ? Number(currentSegment().start_sec) : null);
    if (cursorTime !== null && duration) {
      dom.clockTrack.append(h('span', {
        class: 'clock-cursor',
        style: `left:${(cursorTime / duration) * 100}%;`,
        'aria-hidden': 'true'
      }));
    }

    const segment = currentSegment();
    if (!segment) {
      dom.clockCaption.textContent = 'No captured segment in this run.';
    } else if (evidence) {
      dom.clockCaption.textContent = `${stateTitle(segment.label)} · evidence at ${fmtTime(evidence.time_sec)}`;
    } else {
      dom.clockCaption.textContent = `${stateTitle(segment.label)} · no evidence frame recorded`;
    }
  }

  function renderStateRun(segments) {
    clear(dom.stateRun);
    const selectedSegment = state.segmentId;

    STATE_LABELS.forEach((label, index) => {
      const labelSegments = segments.filter((seg) => seg.label === label);
      const captured = labelSegments.length > 0;
      const selected = labelSegments.some((seg) => seg.segment_id === selectedSegment);
      const row = h('li', {
        class: `state-row${captured ? ' is-captured' : ''}${selected ? ' is-selected' : ''}`
      });

      row.append(h('span', { class: 'state-index', 'aria-hidden': 'true' }, pad2(index + 1)));

      const main = h('div', { class: 'state-main' });
      main.append(h('p', { class: 'state-name' },
        h('span', null, stateTitle(label)),
        h('span', { class: 'state-role' }, label === 'rest' ? 'baseline' : 'expression')
      ));

      if (captured) {
        const list = h('div', { class: 'seg-list' });
        for (const segment of labelSegments) {
          const isSelected = segment.segment_id === selectedSegment;
          list.append(h('button', {
            type: 'button',
            class: 'seg-chip',
            'data-segment-id': segment.segment_id,
            'aria-pressed': isSelected ? 'true' : 'false',
            title: `${fmtRange(segment.start_sec, segment.end_sec)} · attempt_index ${segment.attempt_index} · source ${segment.source} · confidence ${fmtNum(segment.confidence)}`
          },
          h('span', { class: 'seg-time' }, fmtRange(segment.start_sec, segment.end_sec)),
          h('span', { class: 'seg-attempt' }, `attempt ${Number(segment.attempt_index || 0) + 1}`)
          ));
        }
        main.append(list);
      } else {
        main.append(h('span', { class: 'state-empty' }, 'not captured in this run'));
      }

      row.append(main);
      dom.stateRun.append(row);
    });
  }

  /* --------------------------------------------------------------- stage -- */
  function activeRegions() {
    const item = state.itemId ? scoreItem(state.itemId) : null;
    if (state.itemId) {
      const meta = itemMeta(state.itemId);
      if (meta.regions && meta.regions.includes('all')) {
        return { regions: Object.keys(REGION_TITLES), mode: 'active' };
      }
      if (meta.regions && meta.regions.length) {
        return { regions: meta.regions, mode: meta.synk ? 'synk' : 'active' };
      }
      return { regions: [], mode: 'active' };
    }
    const segment = currentSegment();
    if (!segment) return { regions: [], mode: 'active' };
    const regions = STATE_REGIONS[segment.label] || [];
    const mode = segment.label === 'rest' ? 'baseline' : 'active';
    return { regions, mode };
  }

  function renderStage() {
    const segment = currentSegment();
    const evidence = selectedEvidence();
    const item = state.itemId ? scoreItem(state.itemId) : null;
    const itemIsKnown = Boolean(state.itemId);

    /* heading */
    if (segment) {
      const conf = componentConfidence(segment);
      dom.stageTitle.textContent = stateTitle(segment.label);
      dom.stageMeta.textContent = [
        fmtRange(segment.start_sec, segment.end_sec),
        `attempt ${Number(segment.attempt_index || 0) + 1}`,
        segment.source ? `source ${segment.source}` : null,
        `confidence ${fmtNum(conf)}`,
        itemIsKnown ? `tracing ${state.itemId}` : null
      ].filter(Boolean).join(' · ');
    } else {
      dom.stageTitle.textContent = 'No captured segment';
      dom.stageMeta.textContent = 'This run contains no segments.';
    }

    /* plate */
    const active = activeRegions();
    for (const zone of dom.facePlate.querySelectorAll('.zone')) {
      const region = zone.dataset.region;
      zone.classList.toggle('is-active', active.regions.includes(region) && active.mode !== 'baseline');
      zone.classList.toggle('is-synk', active.regions.includes(region) && active.mode === 'synk');
      zone.classList.toggle('is-baseline', active.regions.includes(region) && active.mode === 'baseline');
    }
    if (active.regions.length) {
      const allRegions = active.regions.length === Object.keys(REGION_TITLES).length;
      const names = active.regions.map((region) => REGION_TITLES[region] || region);
      let label;
      if (allRegions) {
        label = active.mode === 'baseline' ? 'rest baseline · whole face'
          : active.mode === 'synk' ? 'synkinesis window · whole face'
          : 'whole face';
      } else {
        const prefix = active.mode === 'synk' ? 'synkinesis window · ' : active.mode === 'baseline' ? 'rest baseline · ' : '';
        label = prefix + names.join(', ');
      }
      dom.zoneLabel.textContent = label;
    } else {
      dom.zoneLabel.textContent = itemIsKnown ? 'no mapped region' : '';
    }

    renderReadout(segment, evidence);
    renderKeyframe(evidence);
    renderWhy();
  }

  function componentConfidence(segment) {
    if (!segment) return null;
    if (segment.confidence !== undefined && segment.confidence !== null) return segment.confidence;
    if (segment.quality !== undefined && segment.quality !== null) return segment.quality;
    return null;
  }

  function renderReadout(segment, evidence) {
    dom.readoutTime.textContent = evidence ? fmtTime(evidence.time_sec) : '—';
    dom.readoutCaption.textContent = evidence ? (evidence.evidence_id || 'evidence frame') : 'no evidence frame';

    clear(dom.readoutList);
    const rows = [];

    if (segment) {
      rows.push(['Segment', segment.segment_id]);
      rows.push(['Window', fmtRange(segment.start_sec, segment.end_sec)]);
      rows.push(['Attempt', `${Number(segment.attempt_index || 0) + 1} of ${segmentsForLabel(segment.label).length}`]);
      rows.push(['Source', segment.source || '—']);
      rows.push(['Quality', fmtNum(segment.quality)]);
    }
    if (evidence) {
      const measurements = Array.isArray(evidence.measurements) ? evidence.measurements : [];
      rows.push(['Measurements', measurements.length ? `${measurements.length} recorded` : 'none · T4 skipped']);
      rows.push(['Overlay', evidence.overlay_path ? 'recorded' : 'not produced']);
    }
    rows.push(['Trace', state.itemId ? `${state.itemId}` : 'segment level']);

    for (const [label, value] of rows) {
      const dd = h('dd');
      if (String(value).startsWith('none') || value === 'not produced') {
        dd.append(h('span', { class: 'is-missing' }, String(value)));
      } else {
        dd.textContent = String(value);
      }
      dom.readoutList.append(h('div', null, h('dt', null, label), dd));
    }
  }

  function renderKeyframe(evidence) {
    clear(dom.keyframeFrame);
    const caption = dom.keyframeCaption;
    clear(caption);

    if (evidence && evidence.keyframe_path) {
      const src = normaliseAssetPath(evidence.keyframe_path);
      const img = h('img', {
        src,
        alt: `Keyframe at ${fmtTime(evidence.time_sec)} for segment ${evidence.segment_id}`,
        loading: 'eager'
      });
      img.addEventListener('error', () => {
        clear(dom.keyframeFrame);
        dom.keyframeFrame.append(keyframeFallback(evidence.keyframe_path));
      });
      dom.keyframeFrame.append(img);
      caption.append(
        h('span', null, 'Peak frame · '),
        h('span', { class: 'fig-time' }, fmtTime(evidence.time_sec)),
        h('span', null, ` · ${evidence.evidence_id}`)
      );
      if (evidence.note) {
        caption.append(h('br'), h('span', null, evidence.note));
      }
    } else {
      dom.keyframeFrame.append(keyframeFallback(null));
      caption.append('No keyframe recorded for this segment.');
    }
  }

  function keyframeFallback(path) {
    const wrap = h('div', { class: 'keyframe-fallback' });
    wrap.innerHTML = `
      <svg viewBox="0 0 64 64" aria-hidden="true">
        <rect x="4" y="4" width="56" height="56" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="4 4"/>
        <path d="M32 12c-8 0-13 6-13 14 0 8 5 15 13 20 8-5 13-12 13-20 0-8-5-14-13-14Z" fill="none" stroke="currentColor" stroke-width="1.4"/>
        <path d="M32 18v22" stroke="currentColor" stroke-width="1" stroke-dasharray="2 2"/>
        <circle cx="25" cy="29" r="1.6" fill="currentColor"/>
        <circle cx="39" cy="29" r="1.6" fill="currentColor"/>
      </svg>`;
    wrap.append(h('span', null, 'Keyframe image unavailable'));
    if (path) wrap.append(h('span', null, String(path)));
    return wrap;
  }

  function renderWhy() {
    clear(dom.whyMeta);
    const itemSelected = Boolean(state.itemId);
    const item = itemSelected ? scoreItem(state.itemId) : null;
    const meta = itemSelected ? itemMeta(state.itemId) : null;
    const segment = currentSegment();
    const evidence = selectedEvidence();

    if (itemSelected) {
      const valueText = itemValueText(item, meta || {});
      const suffix = meta && meta.max && item && !item.missing && item.value !== null ? `/${meta.max}` : '';
      dom.whyTitle.textContent = 'Model rationale';
      dom.whyContext.textContent = `${meta && meta.scale ? meta.scale + ' · ' : ''}${meta ? meta.label : state.itemId} · AI ${valueText}${suffix}`;
      dom.whyText.classList.remove('is-invite');
      dom.whyText.textContent = (item && item.rationale) ? item.rationale : 'No rationale recorded for this item.';

      const confidence = item ? item.confidence : 'unknown';
      dom.whyMeta.append(
        h('span', null, `confidence ${confidence}`),
        h('span', null, ' · '),
        h('span', null, `evidence ${item && item.evidence_ids && item.evidence_ids.length ? item.evidence_ids.join(', ') : (evidence ? evidence.evidence_id + ' (segment level)' : 'none')}`),
        h('span', null, ` · scale total ${fmtNum(scoreFor(meta && meta.scale) ? scoreFor(meta.scale).total : null)}`)
      );
      if (state.itemFallback) {
        const labels = (ITEM_EVIDENCE_LABELS[state.itemId] || []).map(stateTitle).join(', ');
        dom.whyMeta.append(
          h('br'),
          h('span', { class: 'fallback-note' },
            `No captured segment for this item's target state${labels ? ` (${labels})` : ''} — showing the nearest available segment evidence, not item-specific evidence.`)
        );
      }
    } else {
      dom.whyTitle.textContent = 'Segment note';
      dom.whyContext.textContent = segment ? `${stateTitle(segment.label)} · ${segment.segment_id}` : '—';
      dom.whyText.classList.add('is-invite');
      dom.whyText.textContent = (evidence && evidence.note)
        ? evidence.note
        : 'No model note recorded for this segment. Select a score item on the right to trace its rationale and evidence.';
      if (segment) {
        dom.whyMeta.append(
          h('span', null, `segment confidence ${fmtNum(componentConfidence(segment))}`),
          h('span', null, ' · '),
          h('span', null, `quality ${fmtNum(segment.quality)}`),
          h('br'),
          h('span', null, 'Select a score item in the right-hand column to replace this note with that item\'s rationale.')
        );
      }
    }
  }

  /* -------------------------------------------------------------- scales -- */
  function renderGtStatus() {
    const rows = Array.isArray(caseData().gt_comparisons) ? caseData().gt_comparisons : [];
    clear(dom.gtStatus);
    if (!rows.length) {
      dom.gtStatus.className = 'gt-status';
      dom.gtStatus.append(
        h('strong', null, 'No clinician GT loaded'),
        h('span', { class: 'gt-sub' }, 'AI values only — no per-item agreement was computed for this run. The GT column stays empty, not zero.')
      );
      return;
    }
    const compared = rows.filter((row) => row.gt_value !== null && row.ai_value !== null).length;
    const agree = rows.filter((row) => row.agree === true).length;
    dom.gtStatus.className = 'gt-status gt-loaded';
    dom.gtStatus.append(
      h('strong', null, 'Clinician GT loaded'),
      h('span', { class: 'gt-sub' }, `${compared} items compared · ${agree} agree · single-rater reference (P1; not a consensus)`)
    );
  }

  function renderScales() {
    renderGtStatus();
    clear(dom.scales);
    const gt = gtMap();

    for (const scale of SCALE_KEYS) {
      const score = scoreFor(scale);
      const info = SCALE_INFO[scale];
      if (!score) {
        dom.scales.append(h('section', { class: 'scale' },
          h('div', { class: 'scale-head' }, h('div', null, h('h3', null, info.title), h('p', { class: 'scale-range' }, info.range))),
          h('p', { class: 'item-total-note' }, 'This scale was not scored in this run.')
        ));
        continue;
      }

      const section = h('section', {
        class: `scale${score.confidence === 'low' ? ' conf-low' : ''}`,
        'data-scale': scale
      });

      const head = h('div', { class: 'scale-head' });
      head.append(h('div', null,
        h('h3', null, info.title),
        h('p', { class: 'scale-range' }, info.range)
      ));
      const total = h('div', { class: 'scale-total' });
      total.append(h('span', { class: 'total-value' }, scale === 'HB' ? roman(score.total) : fmtNum(score.total)));
      total.append(h('span', { class: 'total-unit' }, info.unit));
      total.append(h('span', { class: 'scale-conf' }, `scale confidence ${score.confidence || 'unknown'}`));
      head.append(total);
      section.append(head);

      section.append(h('div', { class: 'item-head', 'aria-hidden': 'true' },
        h('span', null, 'Item'), h('span', null, 'AI'), h('span', null, 'Conf'), h('span', null, 'GT')
      ));

      const groups = SCALE_GROUPS[scale] || [{ items: (score.items || []).map((item) => item.item_id) }];
      for (const group of groups) {
        if (group.title) {
          section.append(h('div', { class: 'group-head' },
            h('span', { class: 'group-title' }, group.title),
            h('span', { class: 'group-range' }, group.range)
          ));
        }
        for (const itemId of group.items) section.append(buildItemRow(itemId, gt));
      }

      if (scale === 'Sydney') {
        section.append(buildSynkBand(gt));
        const derived = scoreItem('syd.movement_total');
        if (derived) {
          section.append(h('p', { class: 'item-total-note' },
            `Regional movement ${fmtNum(derived.value)}/15 · ${derived.rationale || 'computed by rule engine'}`
          ));
        }
      }

      if (scale === 'Sunnybrook') {
        const derived = scoreItem('sb.composite');
        if (derived) {
          section.append(h('p', { class: 'item-total-note' },
            `Composite ${fmtNum(derived.value)}/100 · ${derived.rationale || 'computed by rule engine'}`
          ));
        }
      }

      if (score.notes) {
        section.append(h('div', { class: 'scale-note' },
          h('details', { class: 'screen-note' },
            h('summary', null, 'Run note'),
            h('p', null, score.notes)
          ),
          h('p', { class: 'print-note' }, `Run note: ${score.notes}`)
        ));
      }

      dom.scales.append(section);
    }

    if (dom.scalesNote) {
      const rows = dom.scales.querySelectorAll('.item-row').length;
      const missingRows = dom.scales.querySelectorAll('.item-row.is-missing').length;
      dom.scalesNote.textContent = `AI output · rule-engine totals · ${missingRows} of ${rows} items missing`;
    }
    renderPrintFooter();
  }

  function buildItemRow(itemId, gt) {
    const meta = itemMeta(itemId);
    const item = scoreItem(itemId);
    const gtRow = gt.get(itemId);
    const missing = !item || item.missing || item.value === null || item.value === undefined;
    const selected = state.itemId === itemId;

    const row = h('button', {
      type: 'button',
      class: `item-row${missing ? ' is-missing' : ''}${gtRow && gtRow.agree === false ? ' is-gt-mismatch' : ''}`,
      'data-item-id': itemId,
      'aria-pressed': selected ? 'true' : 'false'
    });

    row.append(h('span', { class: 'item-name', title: meta.label }, meta.label));

    const valueCell = h('span', { class: 'item-value' });
    if (missing) {
      valueCell.append('missing');
    } else if (meta.roman) {
      valueCell.append(roman(item.value));
    } else {
      valueCell.append(fmtNum(item.value));
      if (meta.max) valueCell.append(h('span', { class: 'item-max' }, `/${meta.max}`));
    }
    row.append(valueCell);

    const confCell = h('span', { class: 'conf-cell' });
    confCell.append(confidenceDot(missing ? 'unknown' : item.confidence));
    row.append(confCell);

    const gtCell = h('span', { class: 'gt-cell' });
    if (gtRow) {
      gtCell.classList.add('gt-present');
      gtCell.append(fmtNum(gtRow.gt_value));
      if (gtRow.delta !== null && gtRow.delta !== undefined && Number(gtRow.delta) !== 0) {
        const sign = Number(gtRow.delta) > 0 ? '+' : '';
        gtCell.append(h('span', { class: `gt-delta${gtRow.agree === false ? ' is-bad' : ''}` }, `Δ${sign}${fmtNum(gtRow.delta)}`));
      } else {
        gtCell.append(h('span', { class: 'gt-delta' }, gtRow.agree === true ? '=' : 'Δ0'));
      }
    } else {
      gtCell.textContent = '—';
      gtCell.title = 'No clinician GT loaded';
    }
    row.append(gtCell);

    if (item && item.rationale) {
      row.append(h('span', { class: 'item-why' }, `AI rationale: ${item.rationale}`));
    }

    const valueText = missing ? 'missing' : (meta.roman ? roman(item.value) : `${fmtNum(item.value)}${meta.max ? ' of ' + meta.max : ''}`);
    row.setAttribute('aria-label', `${meta.scale ? meta.scale + ' ' : ''}${meta.label}: AI ${valueText}, confidence ${missing ? 'unknown' : item.confidence}${gtRow ? `, clinician GT ${fmtNum(gtRow.gt_value)}` : ', no clinician GT'}`);
    return row;
  }

  function buildSynkBand(gt) {
    const score = scoreFor('Sydney');
    const band = h('div', { class: 'synk-band', 'data-group': 'synkinesis' });
    band.append(h('div', { class: 'group-head' },
      h('span', { class: 'group-title' }, 'Synkinesis · separate 0–3'),
      h('span', { class: 'group-range' }, `score ${fmtNum(score && score.synkinesis_total)}/3 · higher is worse`)
    ));
    const itemId = 'syd.synkinesis';
    band.append(buildItemRow(itemId, gt));
    band.append(h('p', { class: 'synk-note' },
      'Reported separately from the 0–15 regional movement total and never added to it (original Sydney; the Prompt 3.0 0–18 composite is a revised score).'
    ));
    return band;
  }

  function renderPrintFooter() {
    if (!dom.printFooter) return;
    const meta = metaOf();
    const entryData = entry();
    const qc = caseData().qc || {};
    const created = String(caseData().created_at || '');
    const stamp = created.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/);
    dom.printFooter.replaceChildren();
    dom.printFooter.append(
      h('p', null,
        `Case ${entryData.id} · video ${meta.video_id || '—'} · source ${entryData.source} · QC ${qc.status || '—'} · `,
        `model ${caseData().model_version || '—'} · prompt ${caseData().prompt_version || '—'} · `,
        stamp ? `run ${stamp[1]} ${stamp[2]} UTC` : 'run time —'
      ),
      h('p', null,
        'Research prototype; mock VLM output on a synthetic smoke-test fixture; T4 landmark measurement skipped. ',
        'Not a clinical assessment or diagnosis. GT comparisons absent unless a clinician label was loaded.'
      )
    );
  }

  /* ------------------------------------------------------------ print/export -- */
  function exportCurrent() {
    const payload = {
      exported_at: new Date().toISOString(),
      case_id: entry().id,
      scenario: entry().scenario,
      source: entry().source,
      case: caseData()
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${metaOf().video_id || 'case'}-${entry().id}-case.json`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  /* ------------------------------------------------------------- keyboard -- */
  function onKeyDown(event) {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const tag = event.target && event.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (event.target && event.target.isContentEditable)) return;

    if (event.key === 'Escape') {
      if (state.itemId) {
        clearItem();
        event.preventDefault();
      }
      return;
    }
    if (event.key === 'p' || event.key === 'P') {
      event.preventDefault();
      window.print();
      return;
    }
    if (/^[1-9]$/.test(event.key)) {
      const index = Number(event.key) - 1;
      if (state.data && state.data.cases[index]) {
        event.preventDefault();
        selectCase(index);
      }
      return;
    }
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      const segments = allSegments();
      if (segments.length < 1) return;
      const currentIndex = segments.findIndex((seg) => seg.segment_id === state.segmentId);
      const delta = event.key === 'ArrowRight' ? 1 : -1;
      const nextIndex = (currentIndex + delta + segments.length) % segments.length;
      event.preventDefault();
      selectSegment(segments[nextIndex].segment_id);
    }
  }

  /* ---------------------------------------------------------------- fatal -- */
  function showFatal(error) {
    dom.fatalDetail.textContent = error && error.message ? error.message : String(error);
    dom.fatal.hidden = false;
    dom.app.dataset.state = 'error';
  }

  /* ------------------------------------------------------------------ render -- */
  function render() {
    if (!state.data) return;
    const segment = currentSegment();
    if (!state.segmentId && allSegments().length) state.segmentId = allSegments()[0].segment_id;
    if (segment && !selectedEvidence() && state.itemId === null) {
      state.evidenceId = firstEvidenceId(state.segmentId);
    }
    renderHeader();
    renderRail();
    renderStage();
    renderScales();
  }

  document.addEventListener('DOMContentLoaded', boot);
})();

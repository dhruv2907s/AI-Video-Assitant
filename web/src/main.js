import './style.css';

const API = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');
const STEPS = ['upload', 'audio', 'transcribing', 'summarising', 'extracting', 'indexing'];
const $ = (id) => document.getElementById(id);

const state = { mode: 'file', lang: 'english', file: null, job: null, health: null, timer: null, started: 0 };

// ── helpers ─────────────────────────────────────────────────────────────────
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const fmtSize = (b) => (b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(1)} MB`);

/** Tiny, safe Markdown: escapes everything, then handles lists, bold, italics and paragraphs. */
function md(text) {
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/(^|\W)_(.+?)_(?=\W|$)/g, '$1<em>$2</em>');
  const out = [];
  let list = null;
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  for (const raw of String(text || '').split('\n')) {
    const line = raw.trimEnd();
    const ul = line.match(/^\s*[-*•]\s+(.*)/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    if (ul || ol) {
      const kind = ul ? 'ul' : 'ol';
      if (list !== kind) { close(); out.push(`<${kind}>`); list = kind; }
      out.push(`<li>${inline((ul || ol)[1])}</li>`);
    } else if (/^\s*(?:[-*•]|\d+[.)])\s*$/.test(line)) {
      // stray marker
    } else if (line.trim() === '') {
      close();
    } else if (list && /^\s{2,}\S/.test(raw)) {
      out.push(`<div class="sub">${inline(line.trim())}</div>`); // continuation under a list item
    } else {
      close();
      out.push(`<p>${inline(line.replace(/^#+\s*/, ''))}</p>`);
    }
  }
  close();
  return out.join('');
}

function alertMsg(text) {
  $('alert').textContent = text;
  $('alert').hidden = !text;
}

async function api(path, opts = {}) {
  const res = await fetch(`${API}${path}`, opts);
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error(body?.detail || `Request failed (${res.status})`);
  return body;
}

// ── server status (Render's free plan sleeps; waking takes up to a minute) ──
function setServer(stateName, text) {
  $('server').dataset.state = stateName;
  $('server').querySelector('span').textContent = text;
}

let waking = null;
function ensureAwake() {
  if (state.health) return Promise.resolve(state.health);
  if (waking) return waking;
  waking = (async () => {
    const started = Date.now();
    const slow = setTimeout(() => setServer('waking', 'Waking the server… (free hosting sleeps when idle, up to a minute)'), 2500);
    while (Date.now() - started < 150000) {
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 20000);
        const h = await api('/health', { signal: ctrl.signal });
        clearTimeout(t);
        clearTimeout(slow);
        state.health = h;
        setServer('ready', 'Server ready');
        applyHealth(h);
        return h;
      } catch { await sleep(4000); }
    }
    clearTimeout(slow);
    setServer('down', 'Server unreachable');
    waking = null;
    throw new Error('The server is not responding right now. Please try again in a minute.');
  })();
  return waking;
}

function applyHealth(h) {
  if (state.lang === 'english' && h.engine) $('engine-note').textContent = `Transcribed with ${h.engine}.`;
  const parts = [];
  if (h.max_minutes) parts.push(`Up to ${h.max_minutes} min`);
  if (h.max_upload_mb) parts.push(`${h.max_upload_mb} MB per file`);
  $('limits').textContent = parts.join(' · ');
  if (!h.sarvam) {
    const b = document.querySelector('[data-lang="hinglish"]');
    b.disabled = true;
    b.title = 'Hinglish is not enabled on this server';
  }
  if (!h.groq) alertMsg('The server is missing its GROQ_API_KEY, so analysis will not run yet.');
  if (!h.captions) $('yt-note').textContent = 'YouTube often blocks downloads from cloud servers. If it does, download the video and upload the file instead.';
}

// ── input ───────────────────────────────────────────────────────────────────
document.querySelectorAll('.seg [data-mode]').forEach((b) => b.addEventListener('click', () => {
  state.mode = b.dataset.mode;
  document.querySelectorAll('.seg [data-mode]').forEach((x) => { x.classList.toggle('is-on', x === b); x.setAttribute('aria-selected', String(x === b)); });
  document.querySelectorAll('[data-mode-panel]').forEach((p) => { p.hidden = p.dataset.modePanel !== state.mode; });
  alertMsg('');
}));

$('lang').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
  if (b.disabled) return;
  state.lang = b.dataset.lang;
  $('lang').querySelectorAll('button').forEach((x) => x.classList.toggle('is-on', x === b));
  $('engine-note').textContent = state.lang === 'hinglish'
    ? 'Transcribed and translated to English with Sarvam AI.'
    : `Transcribed with ${state.health?.engine || 'Groq Whisper'}.`;
}));

function pickFile(f) {
  if (!f) return;
  const maxMb = state.health?.max_upload_mb;
  if (maxMb && f.size > maxMb * 1024 * 1024) { alertMsg(`That file is ${fmtSize(f.size)}; the limit is ${maxMb} MB.`); return; }
  state.file = f;
  $('drop').classList.add('has-file');
  $('drop-main').textContent = f.name;
  $('drop-sub').textContent = `${fmtSize(f.size)} · click to choose a different file`;
  alertMsg('');
}
$('file').addEventListener('change', (e) => pickFile(e.target.files[0]));
['dragenter', 'dragover'].forEach((ev) => $('drop').addEventListener(ev, (e) => { e.preventDefault(); $('drop').classList.add('is-over'); }));
['dragleave', 'drop'].forEach((ev) => $('drop').addEventListener(ev, (e) => { e.preventDefault(); $('drop').classList.remove('is-over'); }));
$('drop').addEventListener('drop', (e) => pickFile(e.dataTransfer.files[0]));

// ── progress ────────────────────────────────────────────────────────────────
function showStep(stage, message, progress) {
  const idx = STEPS.indexOf(stage === 'queued' ? 'audio' : stage);
  document.querySelectorAll('#steps li').forEach((li, i) => {
    li.classList.toggle('is-done', i < idx);
    li.classList.toggle('is-active', i === idx);
  });
  $('pmsg').textContent = message || '';
  const bar = $('bar').parentElement;
  if (typeof progress === 'number') { bar.classList.remove('is-indeterminate'); $('bar').style.width = `${Math.round(progress * 100)}%`; }
  else { bar.classList.add('is-indeterminate'); $('bar').style.width = ''; }
}

function startClock() {
  state.started = Date.now();
  clearInterval(state.timer);
  state.timer = setInterval(() => { $('elapsed').textContent = fmtTime((Date.now() - state.started) / 1000); }, 500);
}

function upload(form) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API}/api/jobs`);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) showStep('upload', `Uploading · ${Math.round((e.loaded / e.total) * 100)}%`, e.loaded / e.total); };
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body?.detail || `Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error('Upload failed. Check your connection and try again.'));
    xhr.send(form);
  });
}

async function poll(id) {
  for (;;) {
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch (e) { await sleep(2500); continue; }
    if (job.stage === 'done') return job;
    if (job.stage === 'error') throw new Error(job.message);
    showStep(job.stage, job.message, typeof job.progress === 'number' ? job.progress : null);
    await sleep(1500);
  }
}

$('go').addEventListener('click', async () => {
  alertMsg('');
  const url = $('url').value.trim();
  if (state.mode === 'file' && !state.file) return alertMsg('Choose a video to upload first.');
  if (state.mode === 'url' && !url) return alertMsg('Paste a YouTube link first.');

  $('go').disabled = true;
  $('progress').hidden = false;
  startClock();
  try {
    showStep('upload', 'Connecting to the server…', null);
    await ensureAwake();
    const form = new FormData();
    form.append('language', state.lang);
    if (state.mode === 'file') form.append('file', state.file);
    else form.append('url', url);
    const { id } = await upload(form);
    showStep('audio', 'Preparing the audio', null);
    const job = await poll(id);
    state.job = job;
    renderResults(job);
  } catch (e) {
    $('progress').hidden = true;
    alertMsg(e.message);
  } finally {
    clearInterval(state.timer);
    $('go').disabled = false;
  }
});

// ── results ─────────────────────────────────────────────────────────────────
function renderResults(job) {
  const r = job.result;
  $('progress').hidden = true;
  $('input').hidden = true;
  $('results').hidden = false;
  $('r-title').textContent = r.title;
  $('r-chips').innerHTML = [r.minutes ? `${Math.round(r.minutes)} min` : null, `${r.words.toLocaleString()} words`, r.engine].filter(Boolean).map((c) => `<span>${esc(c)}</span>`).join('');
  $('c-actions').textContent = r.counts.action_items;
  $('c-decisions').textContent = r.counts.key_decisions;
  $('c-questions').textContent = r.counts.open_questions;
  $('report').href = `${API}/api/jobs/${job.id}/report.md`;
  showTab('summary');
  $('msgs').innerHTML = '';
  $('suggest').hidden = false;
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function showTab(key) {
  const r = state.job.result;
  document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('is-on', b.dataset.tab === key));
  const body = $('tab-body');
  body.classList.toggle('is-transcript', key === 'transcript');
  body.innerHTML = key === 'transcript' ? esc(r.transcript) : md(r[key]);
}
document.querySelectorAll('#tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));

// ── chat ────────────────────────────────────────────────────────────────────
function addMsg(role, html) {
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = html;
  $('msgs').appendChild(div);
  div.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  return div;
}

async function ask(question) {
  question = question.trim();
  if (!question) return;
  $('suggest').hidden = true;
  addMsg('user', esc(question));
  const pending = addMsg('bot is-thinking', 'Searching the transcript…');
  $('q').value = '';
  try {
    const { answer } = await api(`/api/jobs/${state.job.id}/ask`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question }),
    });
    pending.classList.remove('is-thinking');
    pending.innerHTML = md(answer);
  } catch (e) {
    pending.classList.remove('is-thinking');
    pending.textContent = e.message;
  }
}
$('ask').addEventListener('submit', (e) => { e.preventDefault(); ask($('q').value); });
$('suggest').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => ask(b.textContent)));

$('again').addEventListener('click', () => {
  $('results').hidden = true;
  $('input').hidden = false;
  state.job = null;
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

// wake the server as soon as someone opens the page
ensureAwake().catch(() => {});

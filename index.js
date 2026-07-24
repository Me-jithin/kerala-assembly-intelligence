/* ============================================================
   index.js — Kerala Assembly Intelligence Frontend Logic
   ============================================================ */

'use strict';

// ── State ──────────────────────────────────────────────────
const API = 'http://localhost:8001';
let ytPlayer        = null;
let pollTimer       = null;
let currentJobId    = null;
let currentSegments = [];

// ── YouTube IFrame API setup ───────────────────────────────
function onYouTubeIframeAPIReady() {
    // Called by YouTube IFrame API when it loads — player created on demand
}

function initPlayer(videoId) {
    const card = document.getElementById('video-card');
    card.style.display = 'block';

    if (ytPlayer) {
        ytPlayer.loadVideoById(videoId);
        return;
    }
    // First time: create the iframe player
    ytPlayer = new YT.Player('yt-player', {
        width: '100%', height: '100%',
        videoId: videoId,
        playerVars: { rel: 0, modestbranding: 1, playsinline: 1 },
    });
}

function seekTo(seconds) {
    if (ytPlayer && ytPlayer.seekTo) {
        ytPlayer.seekTo(seconds, true);
        ytPlayer.playVideo();
    }
}

// ── Helpers ────────────────────────────────────────────────
function setExample(url) {
    document.getElementById('video-url').value = url;
}

function extractVideoId(url) {
    const m = url.match(/(?:v=|youtu\.be\/|shorts\/|live\/)([A-Za-z0-9_-]{11})/);
    return m ? m[1] : url.trim();
}

function filterLang(tab, mode) {
    const tabEl = document.getElementById(tab === 'summary' ? 'summary-text' : 'article-text');
    if (!tabEl) return;
    const enBlock = tabEl.querySelector('.lang-block-en');
    const mlBlock = tabEl.querySelector('.lang-block-ml');
    
    // Update button styles
    ['all', 'en', 'ml'].forEach(m => {
        const btn = document.getElementById(`lang-${tab}-${m}`);
        if (btn) {
            if (m === mode) {
                btn.style.background = '#1e3a8a';
                btn.style.borderColor = '#3b82f6';
                btn.style.color = '#fff';
            } else {
                btn.style.background = 'transparent';
                btn.style.borderColor = 'rgba(255,255,255,0.2)';
                btn.style.color = '#94a3b8';
            }
        }
    });

    if (mode === 'all') {
        if (enBlock) enBlock.style.display = 'block';
        if (mlBlock) mlBlock.style.display = 'block';
    } else if (mode === 'en') {
        if (enBlock) enBlock.style.display = 'block';
        if (mlBlock) mlBlock.style.display = 'none';
    } else if (mode === 'ml') {
        if (enBlock) enBlock.style.display = 'none';
        if (mlBlock) mlBlock.style.display = 'block';
    }
}

// ── Step Progress UI ───────────────────────────────────────
const STEP_ICONS = {
    pending: n  => `<span class="step-num">${n}</span>`,
    running : () => `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10" stroke-dasharray="40" stroke-dashoffset="10"/></svg>`,
    done    : () => `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"/></svg>`,
    error   : () => `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`,
};

function updateSteps(steps) {
    steps.forEach((step, i) => {
        const li     = document.querySelector(`.step-item[data-step="${i}"]`);
        if (!li) return;
        const icon   = li.querySelector('.step-icon');
        const detail = li.querySelector('.step-detail');

        icon.className = `step-icon ${step.status}`;
        icon.innerHTML = (STEP_ICONS[step.status] || STEP_ICONS.pending)(i + 1);
        detail.textContent = step.detail || (step.status === 'pending' ? 'Waiting...' : '');
    });
}

// ── Main: start pipeline ───────────────────────────────────
async function startPipeline() {
    const url = document.getElementById('video-url').value.trim();
    if (!url) { alert('Please enter a YouTube URL.'); return; }

    const videoId = extractVideoId(url);

    // Reset UI
    document.getElementById('workspace').style.display = 'grid';
    document.getElementById('loading-card').style.display = 'flex';
    document.getElementById('results-card').style.display = 'none';
    document.getElementById('rag-section').style.display = 'none';

    // Reset steps
    document.querySelectorAll('.step-item').forEach((li, i) => {
        li.querySelector('.step-icon').className = 'step-icon pending';
        li.querySelector('.step-icon').innerHTML = `<span class="step-num">${i+1}</span>`;
        li.querySelector('.step-detail').textContent = 'Waiting...';
    });

    // Disable button
    const btn = document.getElementById('process-btn');
    btn.disabled = true;
    btn.innerHTML = `<svg class="spinning" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" stroke-dasharray="40" stroke-dashoffset="10"/></svg> Processing…`;

    // Embed the video
    initPlayer(videoId);

    try {
        // POST to pipeline API
        const res  = await fetch(`${API}/api/process`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url })
        });
        if (!res.ok) throw new Error(`Server error ${res.status}`);
        const { job_id } = await res.json();
        currentJobId = job_id;

        // Start polling for progress every 2 seconds
        if (pollTimer) clearInterval(pollTimer);
        pollTimer = setInterval(() => pollStatus(job_id), 2000);

    } catch (err) {
        showError(`Failed to start pipeline: ${err.message}. Is pipeline_server.py running on port 8001?`);
        btn.disabled = false;
        btn.innerHTML = `<svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"/></svg> Analyse`;
    }
}

// ── Poll job status every 2s ───────────────────────────────
async function pollStatus(jobId) {
    try {
        const res  = await fetch(`${API}/api/status/${jobId}`);
        if (!res.ok) return;
        const data = await res.json();

        // Update progress steps
        updateSteps(data.steps);

        // Update loading message based on running step
        const runningStep = data.steps.find(s => s.status === 'running');
        if (runningStep) {
            document.getElementById('loading-msg').textContent =
                `Step: ${runningStep.name} — ${runningStep.detail || 'Working…'}`;
        }

        if (data.status === 'done') {
            clearInterval(pollTimer);
            renderResults(data.result);
            enableBtn();
        } else if (data.status === 'error') {
            clearInterval(pollTimer);
            showError(`Pipeline failed: ${data.error}`);
            enableBtn();
        }
    } catch (err) {
        // Network hiccup — keep polling
        console.warn('[Poll] Error:', err.message);
    }
}

function enableBtn() {
    const btn = document.getElementById('process-btn');
    btn.disabled = false;
    btn.innerHTML = `<svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"/></svg> Analyse`;
}

// ── Render all results ─────────────────────────────────────
function renderResults(result) {
    document.getElementById('loading-card').style.display = 'none';
    document.getElementById('results-card').style.display = 'block';
    document.getElementById('rag-section').style.display = 'block';

    // Speaker banner
    document.getElementById('speaker-name').textContent =
        result.speaker !== 'Unknown Speaker' ? `Primary Speaker: ${result.speaker}` : 'Speaker Detected';

    // Transcript segments
    currentSegments = result.segments || [];
    renderTranscript(currentSegments);

    // Insights
    const ins = result.insights || {};

    // Summary — English + Malayalam with Language Selector
    const summaryEl = document.getElementById('summary-text');
    let summaryHtml = `
        <div style="display:flex;gap:0.5rem;margin-bottom:1.25rem;padding-bottom:0.75rem;border-bottom:1px solid rgba(255,255,255,0.1)">
            <button onclick="filterLang('summary', 'all')" class="lang-btn active-lang" id="lang-summary-all" style="padding:0.35rem 0.85rem;border-radius:20px;border:1px solid #3b82f6;background:#1e3a8a;color:#fff;font-weight:600;font-size:0.85rem;cursor:pointer">🌐 All / എല്ലാം</button>
            <button onclick="filterLang('summary', 'en')" class="lang-btn" id="lang-summary-en" style="padding:0.35rem 0.85rem;border-radius:20px;border:1px solid rgba(255,255,255,0.2);background:transparent;color:#94a3b8;font-weight:600;font-size:0.85rem;cursor:pointer">🇬🇧 English</button>
            <button onclick="filterLang('summary', 'ml')" class="lang-btn" id="lang-summary-ml" style="padding:0.35rem 0.85rem;border-radius:20px;border:1px solid rgba(255,255,255,0.2);background:transparent;color:#94a3b8;font-weight:600;font-size:0.85rem;cursor:pointer">🇮🇳 മലയാളം</button>
        </div>
        <div class="lang-block-en" style="line-height:1.7;margin-bottom:1.5rem">${escHtml(ins.summary || 'Summary not available.').replace(/\n\n/g, '<br><br>')}</div>
    `;
    if (ins.summary_ml) {
        summaryHtml += `<div class="lang-block-ml" style="padding-top:1.25rem;border-top:1px solid rgba(255,255,255,0.1)">
            <h4 style="color:#60a5fa;margin-bottom:0.75rem;font-size:1.1rem;display:flex;align-items:center;gap:0.5rem">
                <span>🇮🇳</span> മലയാള സംഗ്രഹം (Malayalam Summary)
            </h4>
            <div style="line-height:1.8;color:#e2e8f0;background:rgba(15,23,42,0.4);padding:1rem;border-radius:8px;border:1px solid rgba(96,165,250,0.2)">${escHtml(ins.summary_ml).replace(/\n\n/g, '<br><br>')}</div>
        </div>`;
    }
    summaryEl.innerHTML = summaryHtml;

    // News article — English + Malayalam with Language Selector
    const articleEl = document.getElementById('article-text');
    const rawArticle = ins.news_article || '';
    let articleBody = '';
    const hlMatch = rawArticle.match(/HEADLINE:\s*(.+)/);
    if (hlMatch) {
        const headline = hlMatch[1].trim();
        const body = rawArticle.replace(/HEADLINE:\s*.+/, '').trim();
        articleBody = `<div class="headline">${escHtml(headline)}</div><div style="line-height:1.7">${escHtml(body).replace(/\n\n/g, '<br><br>')}</div>`;
    } else {
        articleBody = `<div style="line-height:1.7">${escHtml(rawArticle).replace(/\n\n/g, '<br><br>')}</div>`;
    }

    let articleHtml = `
        <div style="display:flex;gap:0.5rem;margin-bottom:1.25rem;padding-bottom:0.75rem;border-bottom:1px solid rgba(255,255,255,0.1)">
            <button onclick="filterLang('article', 'all')" class="lang-btn active-lang" id="lang-article-all" style="padding:0.35rem 0.85rem;border-radius:20px;border:1px solid #3b82f6;background:#1e3a8a;color:#fff;font-weight:600;font-size:0.85rem;cursor:pointer">🌐 All / എല്ലാം</button>
            <button onclick="filterLang('article', 'en')" class="lang-btn" id="lang-article-en" style="padding:0.35rem 0.85rem;border-radius:20px;border:1px solid rgba(255,255,255,0.2);background:transparent;color:#94a3b8;font-weight:600;font-size:0.85rem;cursor:pointer">🇬🇧 English</button>
            <button onclick="filterLang('article', 'ml')" class="lang-btn" id="lang-article-ml" style="padding:0.35rem 0.85rem;border-radius:20px;border:1px solid rgba(255,255,255,0.2);background:transparent;color:#94a3b8;font-weight:600;font-size:0.85rem;cursor:pointer">🇮🇳 മലയാളം</button>
        </div>
        <div class="lang-block-en">${articleBody}</div>
    `;
    if (ins.news_article_ml) {
        articleHtml += `<div class="lang-block-ml" style="margin-top:2rem;padding-top:1.5rem;border-top:1px solid rgba(255,255,255,0.1)">
            <h4 style="color:#60a5fa;margin-bottom:0.75rem;font-size:1.1rem;display:flex;align-items:center;gap:0.5rem">
                <span>🇮🇳</span> മലയാള വാർത്താ റിപ്പോർട്ട് (Malayalam News Article)
            </h4>
            <div style="line-height:1.8;color:#e2e8f0;white-space:pre-wrap;background:rgba(15,23,42,0.4);padding:1rem;border-radius:8px;border:1px solid rgba(96,165,250,0.2)">${escHtml(ins.news_article_ml)}</div>
        </div>`;
    }
    articleEl.innerHTML = articleHtml;


    // Questions
    const ql = document.getElementById('question-list');
    ql.innerHTML = '';
    (ins.questions || []).forEach((q, i) => {
        const li = document.createElement('li');
        li.innerHTML = `<div class="q-num">${i+1}</div><div class="q-text">${escHtml(q)}</div>`;
        ql.appendChild(li);
    });

    // Suggestions
    const sl = document.getElementById('suggestion-list');
    sl.innerHTML = '';
    const ICONS = ['🔍', '📜', '🗣️'];
    (ins.suggestions || []).forEach((s, i) => {
        const div = document.createElement('div');
        div.className = 'sug-card';
        div.innerHTML = `
            <div class="sug-icon">${ICONS[i] || '📌'}</div>
            <div>
                <div class="sug-title">${escHtml(s.title || '')}</div>
                <div class="sug-reason">${escHtml(s.reason || '')}</div>
            </div>`;
        sl.appendChild(div);
    });

    // Scroll workspace into view
    document.getElementById('workspace').scrollIntoView({ behavior: 'smooth' });
}

// ── Transcript Rendering ───────────────────────────────────
function renderTranscript(segments, query = '') {
    const container = document.getElementById('transcript-list');
    container.innerHTML = '';

    segments.forEach(seg => {
        const textHtml = query
            ? escHtml(seg.text).replace(
                new RegExp(escRegex(query), 'gi'),
                m => `<mark>${m}</mark>`)
            : escHtml(seg.text);

        const row = document.createElement('div');
        row.className = 'seg-row';
        row.innerHTML = `
            <span class="seg-ts">${seg.timestamp}</span>
            <div>
                ${seg.speaker ? `<div class="seg-speaker">${escHtml(seg.speaker)}</div>` : ''}
                <div class="seg-text">${textHtml}</div>
            </div>`;
        row.addEventListener('click', () => seekTo(seg.seconds));
        container.appendChild(row);
    });

    if (segments.length === 0) {
        container.innerHTML = '<div style="color:var(--text-muted);padding:1rem;text-align:center">No segments match your search.</div>';
    }
}

function filterTranscript() {
    const q = document.getElementById('search-input').value.trim().toLowerCase();
    if (!q) { renderTranscript(currentSegments); return; }
    const filtered = currentSegments.filter(s => s.text.toLowerCase().includes(q));
    renderTranscript(filtered, q);
}

// ── Tab Switching ──────────────────────────────────────────
function switchTab(name, btn) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
    document.getElementById(`tab-${name}`).classList.add('active');
    btn.classList.add('active');
}

// ── Download transcript ────────────────────────────────────
function downloadTranscript() {
    if (!currentSegments.length) return;
    const lines = currentSegments.map(s =>
        `[${s.timestamp}] ${s.speaker ? s.speaker + ': ' : ''}${s.text}`
    );
    const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `assembly_transcript_${Date.now()}.txt`;
    a.click();
}

// ── RAG Search ─────────────────────────────────────────────
async function ragSearch() {
    const q = document.getElementById('rag-input').value.trim();
    if (!q) return;

    const answerBox  = document.getElementById('rag-answer');
    const answerText = document.getElementById('rag-answer-text');
    answerBox.style.display = 'block';
    answerText.textContent  = 'Searching across sessions…';

    try {
        const res = await fetch(`${API}/api/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question: q })
        });
        const data = await res.json();
        answerText.textContent = data.answer || data.detail || 'No answer returned.';
    } catch (err) {
        answerText.textContent = `Error: ${err.message}`;
    }
}

// ── Error display ──────────────────────────────────────────
function showError(msg) {
    document.getElementById('loading-card').style.display = 'none';
    const lc = document.getElementById('loading-card');
    lc.style.display = 'flex';
    lc.innerHTML = `
        <svg width="40" height="40" fill="none" stroke="#f87171" stroke-width="2" viewBox="0 0 24 24">
            <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
        <p style="color:#f87171;font-weight:600">Pipeline Error</p>
        <p style="font-size:0.85rem;max-width:400px;text-align:center">${escHtml(msg)}</p>`;
}

// ── Utils ──────────────────────────────────────────────────
function escHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}
function escRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// ── Spinning CSS for button ────────────────────────────────
const style = document.createElement('style');
style.textContent = `.spinning { animation: spin 0.8s linear infinite; }`;
document.head.appendChild(style);

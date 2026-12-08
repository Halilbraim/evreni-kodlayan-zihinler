/**
 * Editorial UI Renderer & Live State Synchronization (V2 — 20 Scientists)
 * Exports:
 *  - renderApp(rootEl, scientists)
 *  - setActiveChapter(stageId, { indexLabel } = {})
 *  - setScrollProgress(ratio)
 *  - updateAudioUI({ unlocked, muted, musicMuted, playingId, isPlaying, scientists })
 *  - setVisualizerLevel(amplitude)
 *  - toggleIndexDrawer(open)
 *  - dismissCanvasHint()
 */

import '../styles/main.css';

const uiState = {
  scientists: [],
  scientistsById: new Map(),
  sectionsByStage: new Map(),
  chapterDotsByStage: new Map(),
  indexCardsById: new Map(),
  quoteButtonsById: new Map(),
  progressBarEl: null,
  audioToggleBtn: null,
  musicToggleBtn: null,
  indexToggleBtn: null,
  indexDrawerEl: null,
  canvasHintEl: null,
  voiceStatusEl: null,
  vizBars: [],
  isPlaying: false,
  drawerOpen: false,
  hintDismissed: false,
};

const BAR_WEIGHTS = [0.52, 0.88, 1.0, 0.82, 0.48];
const BAR_PHASES = [0.0, 1.35, 2.6, 3.9, 5.15];

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function getShortName(scientist) {
  if (scientist.shortName) return scientist.shortName;
  const parts = scientist.name.trim().split(/\s+/);
  return parts[parts.length - 1] || scientist.name;
}

function renderTopHud(totalCount) {
  return `
    <div id="scroll-progress-bar" aria-hidden="true"></div>
    <header id="top-hud" role="banner">
      <a href="#section-hero" class="hud-brand" data-target="hero" aria-label="Başa dön: Evreni Kodlayan Zihinler">
        <span class="hud-brand-mark" aria-hidden="true"></span>
        <span>EVRENİ KODLAYAN ZİHİNLER</span>
      </a>

      <div class="hud-controls">
        <button
          id="index-toggle"
          class="hud-pill"
          type="button"
          aria-expanded="false"
          aria-controls="scientist-index-drawer"
          aria-label="Tüm ${totalCount} bilim insanı dizinini aç"
        >
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect x="3" y="3" width="7" height="7" rx="1"></rect>
            <rect x="14" y="3" width="7" height="7" rx="1"></rect>
            <rect x="3" y="14" width="7" height="7" rx="1"></rect>
            <rect x="14" y="14" width="7" height="7" rx="1"></rect>
          </svg>
          <span>${totalCount} Dâhi</span>
        </button>

        <button
          id="music-toggle"
          class="hud-pill music-pill"
          type="button"
          data-state="locked"
          aria-pressed="false"
          aria-label="Arka plan müziğini aç veya kapat"
          title="Arka plan müziği"
        >
          <span class="music-pill-icon" aria-hidden="true">
            <svg class="icon-music-on" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
              <path d="M9 18V5l12-2v13"></path>
              <circle cx="6" cy="18" r="3"></circle>
              <circle cx="18" cy="16" r="3"></circle>
            </svg>
            <svg class="icon-music-off" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
              <path d="M9 18V5l12-2v13"></path>
              <circle cx="6" cy="18" r="3"></circle>
              <circle cx="18" cy="16" r="3"></circle>
              <line x1="2" y1="2" x2="22" y2="22"></line>
            </svg>
          </span>
          <span class="music-pill-text">Müzik</span>
        </button>

        <button
          id="audio-toggle"
          class="hud-pill audio-pill"
          type="button"
          data-state="locked"
          aria-pressed="false"
          aria-label="Sesli anlatımı aç veya kapat"
        >
          <span class="audio-pill-icon" aria-hidden="true">
            <svg class="icon-sound-on" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
              <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
            </svg>
            <svg class="icon-sound-off" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
              <line x1="23" y1="9" x2="17" y2="15"></line>
              <line x1="17" y1="9" x2="23" y2="15"></line>
            </svg>
          </span>
          <span id="voice-status">Sesi Etkinleştir</span>
          <span class="audio-viz" aria-hidden="true">
            <span class="viz-bar"></span>
            <span class="viz-bar"></span>
            <span class="viz-bar"></span>
            <span class="viz-bar"></span>
            <span class="viz-bar"></span>
          </span>
        </button>
      </div>
    </header>
  `;
}

function renderChapterRail(scientists) {
  const total = scientists.length;
  const items = [
    {
      target: 'hero',
      activeLabel: 'Giriş',
      hoverLabel: 'Giriş',
      years: '',
      ariaLabel: 'Giriş bölümüne git',
    },
    ...scientists.map((s) => {
      const shortName = getShortName(s);
      return {
        target: s.id,
        activeLabel: `${s.index} / ${total} · ${shortName}`,
        hoverLabel: `${s.index} · ${shortName}`,
        years: s.years,
        ariaLabel: `${s.index} ${s.name} bölümüne git`,
      };
    }),
    {
      target: 'outro',
      activeLabel: 'Sonsöz',
      hoverLabel: 'Sonsöz',
      years: '',
      ariaLabel: 'Sonsöz bölümüne git',
    },
  ];

  return `
    <nav id="chapter-rail" aria-label="Zaman çizelgesi bölüm geçişleri">
      ${items
        .map(
          (item) => `
        <button
          type="button"
          class="chapter-dot"
          data-target="${escapeHtml(item.target)}"
          data-active-label="${escapeHtml(item.activeLabel)}"
          data-hover-label="${escapeHtml(item.hoverLabel)}"
          data-years="${escapeHtml(item.years)}"
          aria-label="${escapeHtml(item.ariaLabel)}"
        >
          <span class="chapter-dot-label">
            <span class="label-main">${escapeHtml(item.hoverLabel)}</span>${
              item.years ? `<span class="label-years">${escapeHtml(item.years)}</span>` : ''
            }
          </span>
          <span class="chapter-dot-pip" aria-hidden="true"></span>
        </button>
      `
        )
        .join('')}
    </nav>
  `;
}

function renderIndexDrawer(scientists) {
  return `
    <div id="scientist-index-drawer" role="dialog" aria-modal="true" aria-hidden="true" aria-labelledby="index-drawer-heading" data-lenis-prevent>
      <div class="index-drawer-backdrop" data-close-drawer="true"></div>
      <div class="index-drawer-panel">
        <div class="index-drawer-header">
          <div>
            <p class="index-drawer-eyebrow">Kronolojik Arşiv</p>
            <h2 id="index-drawer-heading" class="index-drawer-title">Evreni Kodlayan ${scientists.length} Dâhi</h2>
            <p class="index-drawer-sub">MÖ 570 — 1988 · Doğrudan ziyaret etmek istediğiniz bilim insanını seçin</p>
          </div>
          <button id="index-close-btn" type="button" aria-label="Dizini kapat">
            <span>Kapat</span>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <line x1="18" y1="6" x2="6" y2="18"></line>
              <line x1="6" y1="6" x2="18" y2="18"></line>
            </svg>
          </button>
        </div>

        <div class="index-grid" role="list">
          ${scientists
            .map(
              (s) => `
            <button
              type="button"
              class="index-card"
              role="listitem"
              data-target="${escapeHtml(s.id)}"
              style="--card-accent: ${escapeHtml(s.accentHex)};"
            >
              <span class="index-card-top">
                <span class="index-card-num">${escapeHtml(s.index)}</span>
                <span class="index-card-years">${escapeHtml(s.years)}</span>
              </span>
              <span class="index-card-name">${escapeHtml(s.name)}</span>
              <span class="index-card-meta">${escapeHtml(s.country)} · <span lang="${escapeHtml(s.langCode)}">${escapeHtml(s.languageLabel)}</span></span>
            </button>
          `
            )
            .join('')}
        </div>
      </div>
    </div>
  `;
}

function renderCanvasHint() {
  return `
    <div id="canvas-hint" aria-hidden="true">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
        <path d="M5 9l-3 3 3 3"></path>
        <path d="M19 9l3 3-3 3"></path>
        <path d="M2 12h20"></path>
      </svg>
      <span>Büstü döndürmek için sürükle · Parçacıklar için tıkla</span>
    </div>
  `;
}

function renderHeroSection() {
  return `
    <section id="section-hero" class="stage-section hero-section" data-stage="hero">
      <div class="hero-inner hero-content">
        <p class="hero-eyebrow">Matematik ve Fiziğin Mimarları</p>
        <h1 class="hero-title">
          Evreni Kodlayan<br />
          <em>Zihinler</em>
        </h1>
        <p class="hero-lead">
          Pisagor’dan Feynman’a, doğanın görünmez yasalarını insanlığa armağan eden yirmi büyük deha.
          Üç boyutlu büstler, özgün dillerindeki sözleri ve sinematik müzik eşliğinde zaman içinde bir yolculuk.
        </p>
        <div class="hero-actions">
          <button id="start-journey-btn" class="cta-btn" type="button">
            <span>Sesi Aç ve Yolculuğa Başla</span>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <line x1="12" y1="5" x2="12" y2="19"></line>
              <polyline points="19 12 12 19 5 12"></polyline>
            </svg>
          </button>
          <p class="hero-audio-note">8 farklı dilde özgün seslendirme · Etkileşimli 3 boyutlu sergi</p>
        </div>
      </div>

      <div class="scroll-cue" aria-hidden="true">
        <span>Kaydır</span>
        <span class="scroll-cue-line"></span>
      </div>
    </section>
  `;
}

function renderScientistSection(scientist) {
  const isRtl = typeof scientist.langCode === 'string' && scientist.langCode.toLowerCase().startsWith('ar');
  const discoveriesHtml = scientist.discoveries
    .map(
      (item) => `
      <li class="discovery-row">
        <div class="discovery-head">
          <span class="discovery-title">${escapeHtml(item.title)}</span>
          <span class="discovery-tag">${escapeHtml(item.tag)}</span>
        </div>
        <p class="discovery-detail">${escapeHtml(item.detail)}</p>
      </li>
    `
    )
    .join('');

  return `
    <section
      id="section-${escapeHtml(scientist.id)}"
      class="stage-section scientist-section"
      data-stage="${escapeHtml(scientist.id)}"
      data-align="${escapeHtml(scientist.align)}"
      style="--accent: ${escapeHtml(scientist.accentHex)}; --bg-tint: ${escapeHtml(scientist.bgTintHex)};"
    >
      <div class="scientist-sticky">
        <div class="scientist-shell">
          <article class="scientist-panel" aria-labelledby="heading-${escapeHtml(scientist.id)}">
            <div class="scientist-meta">
              <span class="scientist-index">${escapeHtml(scientist.index)}</span>
              <span class="meta-rule" aria-hidden="true"></span>
              <span class="scientist-years">${escapeHtml(scientist.years)}</span>
              <span class="meta-dot" aria-hidden="true">·</span>
              <span class="scientist-country">${escapeHtml(scientist.country)}</span>
            </div>

            <h2 id="heading-${escapeHtml(scientist.id)}" class="scientist-name">
              ${escapeHtml(scientist.name)}
            </h2>
            <p class="scientist-role">${escapeHtml(scientist.role)}</p>
            <p class="scientist-bio">${escapeHtml(scientist.bio)}</p>

            <ul class="discoveries-list" aria-label="${escapeHtml(scientist.name)} başlıca keşifleri">
              ${discoveriesHtml}
            </ul>

            <div class="scientist-quote-block">
              <span class="quote-lang quote-lang-tag" lang="${escapeHtml(scientist.langCode)}">${escapeHtml(scientist.languageLabel)}</span>
              <blockquote
                class="quote-original"
                lang="${escapeHtml(scientist.langCode)}"${isRtl ? ' dir="rtl"' : ''}
              >
                “${escapeHtml(scientist.quoteOriginal)}”
              </blockquote>
              <p class="quote-tr">${escapeHtml(scientist.quoteTr)}</p>

              <button
                type="button"
                class="quote-play-btn"
                data-scientist-id="${escapeHtml(scientist.id)}"
                aria-pressed="false"
                aria-label="${escapeHtml(scientist.name)} sözünü ${escapeHtml(scientist.languageLabel)} dilinde dinle"
              >
                <span class="quote-play-icon" aria-hidden="true">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
                    <polygon points="6 4 20 12 6 20 6 4"></polygon>
                  </svg>
                </span>
                <span class="quote-play-label">Orijinal Dilde Dinle</span>
                <span class="quote-wave" aria-hidden="true">
                  <span></span>
                  <span></span>
                  <span></span>
                  <span></span>
                </span>
              </button>
            </div>
          </article>
        </div>
      </div>
    </section>
  `;
}

function renderOutroSection(scientists) {
  const lineage = scientists
    .map((s) => `<span>${escapeHtml(getShortName(s))}</span>`)
    .join('<span aria-hidden="true">·</span>');

  return `
    <section id="section-outro" class="stage-section outro-section" data-stage="outro">
      <div class="outro-inner outro-content">
        <p class="outro-eyebrow">Sonsöz</p>
        <h2 class="outro-title">Evren Hâlâ Aynı Dilde Konuşuyor</h2>
        <p class="outro-text">
          Pisagor’un sayılarla duyduğu uyumdan Feynman’ın bitmeyen merakına uzanan bu iki bin beş yüz yıllık
          çizgi kapanmış bir tarih değil; sormaya cesaret eden her yeni zihinle devam eden ortak bir insanlık mirasıdır.
        </p>
        <div class="outro-lineage" aria-label="Yolculuktaki yirmi bilim insanı">
          ${lineage}
        </div>
        <button id="back-to-top-btn" class="cta-btn cta-btn--ghost" type="button">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <line x1="12" y1="19" x2="12" y2="5"></line>
            <polyline points="5 12 12 5 19 12"></polyline>
          </svg>
          <span>Yolculuğun Başına Dön</span>
        </button>
      </div>
    </section>
  `;
}

export function renderApp(rootEl, scientists) {
  if (!rootEl) {
    throw new Error('renderApp: rootEl bulunamadı.');
  }

  uiState.scientists = Array.isArray(scientists) ? scientists : [];
  uiState.scientistsById.clear();
  uiState.sectionsByStage.clear();
  uiState.chapterDotsByStage.clear();
  uiState.indexCardsById.clear();
  uiState.quoteButtonsById.clear();
  uiState.drawerOpen = false;
  uiState.hintDismissed = false;

  for (const s of uiState.scientists) {
    uiState.scientistsById.set(s.id, s);
  }

  rootEl.innerHTML = `
    ${renderTopHud(uiState.scientists.length)}
    ${renderChapterRail(uiState.scientists)}
    ${renderIndexDrawer(uiState.scientists)}
    ${renderCanvasHint()}
    <main class="stages-root">
      ${renderHeroSection()}
      ${uiState.scientists.map(renderScientistSection).join('')}
      ${renderOutroSection(uiState.scientists)}
    </main>
  `;

  uiState.progressBarEl = rootEl.querySelector('#scroll-progress-bar');
  uiState.audioToggleBtn = rootEl.querySelector('#audio-toggle');
  uiState.musicToggleBtn = rootEl.querySelector('#music-toggle');
  uiState.indexToggleBtn = rootEl.querySelector('#index-toggle');
  uiState.indexDrawerEl = rootEl.querySelector('#scientist-index-drawer');
  uiState.canvasHintEl = rootEl.querySelector('#canvas-hint');
  uiState.voiceStatusEl = rootEl.querySelector('#voice-status');
  uiState.vizBars = Array.from(rootEl.querySelectorAll('#top-hud .viz-bar'));

  rootEl.querySelectorAll('.stage-section[data-stage]').forEach((section) => {
    const stage = section.getAttribute('data-stage');
    if (stage) uiState.sectionsByStage.set(stage, section);
  });

  rootEl.querySelectorAll('.chapter-dot[data-target]').forEach((dot) => {
    const target = dot.getAttribute('data-target');
    if (target) uiState.chapterDotsByStage.set(target, dot);
  });

  rootEl.querySelectorAll('#scientist-index-drawer .index-card[data-target]').forEach((card) => {
    const id = card.getAttribute('data-target');
    if (id) uiState.indexCardsById.set(id, card);
  });

  rootEl.querySelectorAll('.quote-play-btn[data-scientist-id]').forEach((btn) => {
    const id = btn.getAttribute('data-scientist-id');
    if (id) uiState.quoteButtonsById.set(id, btn);
  });

  // Wire drawer backdrop & explicit close button safely without duplicating #index-toggle
  const closeBtn = rootEl.querySelector('#index-close-btn');
  const backdrop = rootEl.querySelector('.index-drawer-backdrop');
  if (closeBtn) {
    closeBtn.addEventListener('click', () => toggleIndexDrawer(false));
  }
  if (backdrop) {
    backdrop.addEventListener('click', () => toggleIndexDrawer(false));
  }

  // Gently dismiss 3D interaction hint on first canvas pointer interaction
  const canvasEl = document.getElementById('webgl-canvas');
  if (canvasEl) {
    canvasEl.addEventListener('pointerdown', dismissCanvasHint, { once: true, passive: true });
  }

  setActiveChapter('hero');
  setScrollProgress(0);
  updateAudioUI({
    unlocked: false,
    muted: true,
    musicMuted: true,
    playingId: null,
    isPlaying: false,
    scientists: uiState.scientists,
  });
}

export function setActiveChapter(stageId, { indexLabel } = {}) {
  if (!stageId) return;

  for (const [stage, dot] of uiState.chapterDotsByStage.entries()) {
    const active = stage === stageId;
    dot.classList.toggle('is-active', active);

    const mainLabelEl = dot.querySelector('.label-main');
    const yearsEl = dot.querySelector('.label-years');

    if (active) {
      dot.setAttribute('aria-current', 'true');
      if (mainLabelEl) {
        mainLabelEl.textContent = indexLabel || dot.dataset.activeLabel || dot.dataset.hoverLabel || '';
      }
      if (yearsEl) yearsEl.style.display = 'none';
    } else {
      dot.removeAttribute('aria-current');
      if (mainLabelEl) {
        mainLabelEl.textContent = dot.dataset.hoverLabel || '';
      }
      if (yearsEl) yearsEl.style.display = '';
    }
  }

  for (const [stage, section] of uiState.sectionsByStage.entries()) {
    section.classList.toggle('is-active', stage === stageId);
  }

  for (const [id, card] of uiState.indexCardsById.entries()) {
    card.classList.toggle('is-active', id === stageId);
  }

  const scientist = uiState.scientistsById.get(stageId);
  const accent = scientist ? scientist.accentHex : '#d4a853';
  document.documentElement.style.setProperty('--active-accent', accent);
  document.body.dataset.activeStage = stageId;
}

export function setScrollProgress(ratio) {
  if (!uiState.progressBarEl) return;
  const clamped = Number.isFinite(ratio) ? Math.max(0, Math.min(1, ratio)) : 0;
  uiState.progressBarEl.style.transform = `scaleX(${clamped.toFixed(4)})`;
}

export function toggleIndexDrawer(open) {
  const next = typeof open === 'boolean' ? open : !uiState.drawerOpen;
  uiState.drawerOpen = next;

  if (uiState.indexDrawerEl) {
    // Move focus out BEFORE applying aria-hidden="true" so Chromium never logs a focus/aria-hidden warning
    if (!next && document.activeElement && uiState.indexDrawerEl.contains(document.activeElement)) {
      document.activeElement.blur();
    }
    uiState.indexDrawerEl.classList.toggle('is-open', next);
    uiState.indexDrawerEl.setAttribute('aria-hidden', String(!next));
  }

  if (uiState.indexToggleBtn) {
    uiState.indexToggleBtn.setAttribute('aria-expanded', String(next));
  }

  document.body.classList.toggle('drawer-open', next);
  return next;
}

export function dismissCanvasHint() {
  if (uiState.hintDismissed) return;
  uiState.hintDismissed = true;
  if (uiState.canvasHintEl) {
    uiState.canvasHintEl.classList.add('is-dismissed');
  }
}

export function updateAudioUI({
  unlocked = false,
  muted = true,
  musicMuted,
  playingId = null,
  isPlaying = false,
  scientists,
} = {}) {
  const list = Array.isArray(scientists) && scientists.length > 0 ? scientists : uiState.scientists;
  const activeScientist = playingId
    ? list.find((s) => s.id === playingId) || uiState.scientistsById.get(playingId) || null
    : null;

  uiState.isPlaying = Boolean(isPlaying && !muted && unlocked);

  if (uiState.musicToggleBtn) {
    const isMusicOff = typeof musicMuted === 'boolean' ? musicMuted : muted;
    const musicState = !unlocked ? 'locked' : isMusicOff ? 'muted' : 'on';
    const musicActive = musicState === 'on';
    uiState.musicToggleBtn.dataset.state = musicState;
    uiState.musicToggleBtn.setAttribute('aria-pressed', String(musicActive));
    uiState.musicToggleBtn.setAttribute(
      'aria-label',
      musicActive ? 'Arka plan müziğini kapat' : 'Arka plan müziğini aç'
    );
  }

  if (uiState.audioToggleBtn && uiState.voiceStatusEl) {
    let state = 'locked';
    let statusText = 'Sesi Etkinleştir';
    let pressed = false;

    if (!unlocked) {
      state = 'locked';
      statusText = 'Sesi Etkinleştir';
      pressed = false;
    } else if (muted) {
      state = 'muted';
      statusText = 'Ses Kısıldı';
      pressed = false;
    } else if (isPlaying && activeScientist) {
      state = 'playing';
      statusText = `${activeScientist.name} · ${activeScientist.languageLabel}`;
      pressed = true;
    } else {
      state = 'ready';
      statusText = 'Ses Açık · Hazır';
      pressed = true;
    }

    uiState.audioToggleBtn.dataset.state = state;
    uiState.audioToggleBtn.setAttribute('aria-pressed', String(pressed));
    uiState.voiceStatusEl.textContent = statusText;
  }

  for (const [id, btn] of uiState.quoteButtonsById.entries()) {
    const active = Boolean(isPlaying && !muted && unlocked && playingId === id);
    btn.classList.toggle('is-playing', active);
    btn.setAttribute('aria-pressed', String(active));
    const labelEl = btn.querySelector('.quote-play-label');
    if (labelEl) {
      labelEl.textContent = active ? 'Konuşuyor...' : 'Orijinal Dilde Dinle';
    }
  }

  if (!uiState.isPlaying) {
    setVisualizerLevel(0);
  }
}

export function setVisualizerLevel(amplitude) {
  const bars = uiState.vizBars;
  if (!bars || bars.length === 0) return;

  const amp = Number.isFinite(amplitude) ? Math.max(0, Math.min(1, amplitude)) : 0;
  const now = performance.now() * 0.011;

  for (let i = 0; i < bars.length; i++) {
    const weight = BAR_WEIGHTS[i % BAR_WEIGHTS.length];
    let scale = 0.18;

    if (amp > 0.01) {
      const ripple = 0.78 + 0.22 * Math.sin(now + BAR_PHASES[i % BAR_PHASES.length]);
      scale = Math.min(1, 0.2 + amp * 0.85 * weight * ripple);
    }

    bars[i].style.transform = `scaleY(${scale.toFixed(3)})`;
  }
}

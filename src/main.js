import { SCIENTISTS } from './data/scientists.js';
import {
  dismissCanvasHint,
  renderApp,
  setActiveChapter,
  setScrollProgress,
  setVisualizerLevel,
  toggleIndexDrawer,
  updateAudioUI,
} from './ui/renderContent.js';
import { AudioManager } from './audio/AudioManager.js';
import { SceneManager } from './scene/SceneManager.js';
import { createScrollChoreography } from './scene/scrollChoreography.js';

function bootstrap() {
  const appRoot = document.getElementById('app');
  const canvas = document.getElementById('webgl-canvas');

  if (!appRoot || !canvas) {
    throw new Error('Evreni Kodlayan Zihinler: #app veya #webgl-canvas bulunamadı.');
  }

  // 1. Render V2 20-scientist editorial DOM (imports src/styles/main.css)
  renderApp(appRoot, SCIENTISTS);

  const scientistIds = new Set(SCIENTISTS.map((s) => s.id));
  const firstScientistId = SCIENTISTS[0]?.id || 'pythagoras';

  // 2. Initialize cinematic Web Audio voice & AmbientScore engine
  const audioManager = new AudioManager(SCIENTISTS);
  audioManager.onStateChange((state) => {
    updateAudioUI({
      ...state,
      scientists: SCIENTISTS,
    });
  });

  // 3. Initialize real-time Three.js WebGL scene (Hero Astrolabe + 20 3D Busts + Interactive Cosmos)
  const sceneManager = new SceneManager(canvas, SCIENTISTS, {
    onCanvasClick: (xRatio) => {
      audioManager.playInteractionSpark(xRatio);
    },
    onFirstInteract: () => {
      dismissCanvasHint();
    },
  });

  // Sync audio amplitude -> active 3D bust/halo voice reactivity & HUD equalizer in single rAF loop
  sceneManager.setTickCallback(() => {
    const amp = audioManager.getAmplitude();
    sceneManager.setAudioLevel(amp);
    setVisualizerLevel(amp);
  });
  sceneManager.start();

  // 4. Wire Lenis + GSAP ScrollTrigger choreography across all 22 stages
  const choreography = createScrollChoreography({
    sceneManager,
    scientists: SCIENTISTS,
    onStageChange: (stageId, stageIndex) => {
      setActiveChapter(stageId);
      audioManager.playTransitionCue(stageIndex);
    },
    onScientistSettle: (scientistId) => {
      audioManager.playScientist(scientistId);
    },
    onScrollProgress: (ratio) => {
      setScrollProgress(ratio);
    },
    settleDelayMs: 220,
  });

  // 5. Bind interactive HUD, Drawer, Quote & Navigation controls

  // Hero primary CTA: unlock audio + start ambient score + glide smoothly to 01 Pythagoras
  const startBtn = document.getElementById('start-journey-btn');
  if (startBtn) {
    startBtn.addEventListener('click', async () => {
      await audioManager.unlock();
      choreography.scrollToSection(firstScientistId, { duration: 1.2 });
      audioManager.playScientist(firstScientistId, { force: false });
    });
  }

  // Top HUD Voice Audio Pill: unlock if locked, else toggle voice mute cleanly
  const audioToggleBtn = document.getElementById('audio-toggle');
  if (audioToggleBtn) {
    audioToggleBtn.addEventListener('click', async () => {
      if (!audioManager.isUnlocked()) {
        await audioManager.unlock();
        const activeStage = choreography.getActiveStage();
        if (scientistIds.has(activeStage)) {
          audioManager.playScientist(activeStage);
        }
      } else {
        audioManager.setMuted(!audioManager.isMuted());
      }
    });
  }

  // Top HUD Independent Ambient Music Toggle
  const musicToggleBtn = document.getElementById('music-toggle');
  if (musicToggleBtn) {
    musicToggleBtn.addEventListener('click', async () => {
      if (!audioManager.isUnlocked()) {
        await audioManager.unlock();
      } else {
        audioManager.setMusicMuted(!audioManager.isMusicMuted());
      }
    });
  }

  // Top HUD "20 Dâhi" Index Drawer Toggle
  const indexToggleBtn = document.getElementById('index-toggle');
  if (indexToggleBtn) {
    indexToggleBtn.addEventListener('click', () => {
      toggleIndexDrawer();
    });
  }

  // Index Drawer scientist cards: close drawer & smooth-scroll directly to selected genius
  appRoot.querySelectorAll('#scientist-index-drawer .index-card[data-target]').forEach((card) => {
    card.addEventListener('click', () => {
      const target = card.getAttribute('data-target');
      toggleIndexDrawer(false);
      if (target) {
        choreography.scrollToSection(target, { duration: 1.15 });
      }
    });
  });

  // Top-left brand anchor smooth scroll back to Hero
  const brandLink = appRoot.querySelector('.hud-brand');
  if (brandLink) {
    brandLink.addEventListener('click', (e) => {
      e.preventDefault();
      toggleIndexDrawer(false);
      choreography.scrollToSection('hero', { duration: 1.2 });
    });
  }

  // Scientist quote "Orijinal Dilde Dinle" replay buttons (always forces replay from start)
  appRoot.querySelectorAll('.quote-play-btn[data-scientist-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-scientist-id');
      if (id) {
        audioManager.playScientist(id, { force: true });
      }
    });
  });

  // Right vertical 22-stop timeline rail dots
  appRoot.querySelectorAll('.chapter-dot[data-target]').forEach((dot) => {
    dot.addEventListener('click', () => {
      const target = dot.getAttribute('data-target');
      if (target) {
        choreography.scrollToSection(target, { duration: 1.05 });
      }
    });
  });

  // Outro "Yolculuğun Başına Dön" button
  const backToTopBtn = document.getElementById('back-to-top-btn');
  if (backToTopBtn) {
    backToTopBtn.addEventListener('click', () => {
      choreography.scrollToSection('hero', { duration: 1.35 });
    });
  }

  // 6. Keyboard navigation & shortcuts (ArrowDown/PageDown, ArrowUp/PageUp, M, Escape)
  const onKeyDown = async (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;

    const drawerOpen = document.body.classList.contains('drawer-open');

    if (e.key === 'Escape') {
      if (drawerOpen) {
        e.preventDefault();
        toggleIndexDrawer(false);
      }
      return;
    }

    if (e.key === 'm' || e.key === 'M') {
      e.preventDefault();
      if (!audioManager.isUnlocked()) {
        await audioManager.unlock();
      } else {
        audioManager.setMuted(!audioManager.isMuted());
      }
      return;
    }

    if (drawerOpen) return;

    if (e.key === 'ArrowDown' || e.key === 'PageDown') {
      e.preventDefault();
      choreography.stepStage(1);
    } else if (e.key === 'ArrowUp' || e.key === 'PageUp') {
      e.preventDefault();
      choreography.stepStage(-1);
    }
  };
  window.addEventListener('keydown', onKeyDown);

  // Clean up on page unload
  window.addEventListener('beforeunload', () => {
    window.removeEventListener('keydown', onKeyDown);
    choreography.destroy();
    sceneManager.dispose();
    audioManager.destroy();
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}

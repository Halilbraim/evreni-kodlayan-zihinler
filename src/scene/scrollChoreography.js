import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import { clamp } from './sculptures/utils.js';

gsap.registerPlugin(ScrollTrigger);

function smooth01(t) {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

/**
 * Orchestrates Lenis smooth scroll + GSAP ScrollTrigger choreography across all
 * 22 editorial stages (`hero` + 20 scientists + `outro`), feeds scrubbed stage
 * weights and progress into `SceneManager`, drives the top scroll progress bar,
 * runs tasteful staggered GSAP editorial text reveals, prevents skipped-chapter
 * voice/texture thrashing during index-drawer/rail jumps, and debounces resizes.
 */
export function createScrollChoreography({
  sceneManager,
  scientists = [],
  onStageChange,
  onScientistSettle,
  onScrollProgress,
  settleDelayMs = 220,
}) {
  const scientistIds = new Set(scientists.map((s) => s.id));
  const stageEls = Array.from(document.querySelectorAll('.stage-section[data-stage]'));
  const stages = stageEls.map((el, idx) => ({
    id: el.getAttribute('data-stage'),
    index: idx,
    el,
  }));

  const stageById = new Map(stages.map((s) => [s.id, s]));

  const reducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // 1. Lenis smooth scroll synchronized cleanly with gsap.ticker + ScrollTrigger
  const lenis = new Lenis({
    lerp: reducedMotion ? 1.0 : 0.088,
    smoothWheel: !reducedMotion,
    wheelMultiplier: 0.96,
    touchMultiplier: 1.45,
  });

  const onLenisScroll = () => {
    ScrollTrigger.update();
    syncSceneFromScroll();
  };
  lenis.on('scroll', onLenisScroll);

  const onGsapTick = (timeSec) => {
    lenis.raf(timeSec * 1000);
  };
  gsap.ticker.add(onGsapTick);
  gsap.ticker.lagSmoothing(0);

  // Track active stage, programmatic jump target, staggered reveals & timers
  let currentStageId = stages[0]?.id || 'hero';
  let jumpTargetId = null;
  let jumpFallbackTimer = null;
  let settleTimer = null;
  let resizeTimer = null;
  const revealedPanels = new Set();

  function clearProgrammaticJump() {
    if (jumpFallbackTimer !== null) {
      clearTimeout(jumpFallbackTimer);
      jumpFallbackTimer = null;
    }
    if (jumpTargetId !== null) {
      jumpTargetId = null;
      if (typeof sceneManager.setProgrammaticJump === 'function') {
        sceneManager.setProgrammaticJump(null);
      }
    }
  }

  /**
   * Tasteful staggered editorial reveal for a scientist panel on first entry.
   * Never leaves any panel permanently hidden after direct jumps.
   */
  function revealPanel(stageId) {
    if (reducedMotion || revealedPanels.has(stageId)) return;
    if (jumpTargetId && stageId !== jumpTargetId) return;

    const entry = stageById.get(stageId);
    if (!entry) return;
    const panel = entry.el.querySelector('.scientist-panel');
    if (!panel) return;

    revealedPanels.add(stageId);
    const items = panel.querySelectorAll(
      '.scientist-meta, .scientist-name, .scientist-role, .scientist-bio, .discovery-row, .scientist-quote-block'
    );
    if (!items.length) return;

    gsap.fromTo(
      items,
      { opacity: 0.14, y: 14 },
      {
        opacity: 1,
        y: 0,
        duration: 0.58,
        stagger: 0.045,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        overwrite: 'auto',
      }
    );
  }

  function scheduleScientistSettle(stageId) {
    if (settleTimer !== null) {
      clearTimeout(settleTimer);
      settleTimer = null;
    }

    if (!scientistIds.has(stageId)) {
      return;
    }

    settleTimer = window.setTimeout(() => {
      settleTimer = null;
      if (currentStageId === stageId && typeof onScientistSettle === 'function') {
        onScientistSettle(stageId);
      }
    }, settleDelayMs);
  }

  function activateStage(stageId, { force = false } = {}) {
    if (!stageId) return;

    // While gliding across skipped chapters during a drawer/rail jump, wait for the destination
    if (jumpTargetId && stageId !== jumpTargetId && !force) {
      return;
    }

    if (jumpTargetId && stageId === jumpTargetId) {
      clearProgrammaticJump();
    }

    if (stageId === currentStageId && !force) return;
    currentStageId = stageId;
    revealPanel(stageId);

    const entry = stageById.get(stageId);
    if (typeof onStageChange === 'function') {
      onStageChange(stageId, entry ? entry.index : 0);
    }
    scheduleScientistSettle(stageId);
  }

  // 2. Continuous scrubbed stage weight, internal progress & global progress bar ratio
  const weights = {};
  const progresses = {};
  for (const s of stages) {
    weights[s.id] = s.id === 'hero' ? 1 : 0;
    progresses[s.id] = 0;
  }

  function syncSceneFromScroll() {
    const vh = Math.max(1, window.innerHeight);
    const docEl = document.documentElement;
    const maxScroll = Math.max(1, docEl.scrollHeight - vh);
    const scrollRatio = clamp((window.scrollY || docEl.scrollTop || 0) / maxScroll, 0, 1);

    if (typeof onScrollProgress === 'function') {
      onScrollProgress(scrollRatio);
    }

    const enterStart = vh * 0.78;
    const enterEnd = vh * 0.22;
    const transitionSpan = Math.max(1, enterStart - enterEnd);

    let dominantStage = currentStageId;
    let maxWeight = -1;

    for (let i = 0; i < stages.length; i++) {
      const { id, el } = stages[i];
      const rect = el.getBoundingClientRect();
      const isFirst = i === 0;
      const isLast = i === stages.length - 1;

      const enterFactor = isFirst
        ? 1
        : smooth01((enterStart - rect.top) / transitionSpan);
      const exitFactor = isLast
        ? 1
        : smooth01((rect.bottom - enterEnd) / transitionSpan);

      const w = enterFactor * exitFactor;
      weights[id] = w;

      if (id === 'hero') {
        progresses[id] = clamp(-rect.top / Math.max(1, rect.height * 0.75), 0, 1);
      } else if (id === 'outro') {
        progresses[id] = clamp((vh * 0.85 - rect.top) / Math.max(1, vh * 0.85), 0, 1);
      } else {
        const travel = Math.max(1, rect.height - vh * 0.3);
        progresses[id] = clamp((vh * 0.3 - rect.top) / travel, 0, 1);
      }

      if (w > maxWeight) {
        maxWeight = w;
        dominantStage = id;
      }
    }

    sceneManager.setStageState({
      weights,
      progresses,
      activeStage: jumpTargetId || dominantStage,
    });

    if (dominantStage && dominantStage !== currentStageId) {
      activateStage(dominantStage);
    }
  }

  // 3. GSAP ScrollTriggers per stage for scrubbed updates, text reveals & chapter band
  const triggers = [];

  for (let i = 0; i < stages.length; i++) {
    const { id, el } = stages[i];

    triggers.push(
      ScrollTrigger.create({
        trigger: el,
        start: 'top 85%',
        end: 'bottom 15%',
        scrub: true,
        onUpdate: syncSceneFromScroll,
      })
    );

    triggers.push(
      ScrollTrigger.create({
        trigger: el,
        start: 'top 54%',
        end: 'bottom 46%',
        onEnter: () => activateStage(id),
        onEnterBack: () => activateStage(id),
      })
    );

    if (scientistIds.has(id)) {
      triggers.push(
        ScrollTrigger.create({
          trigger: el,
          start: 'top 76%',
          onEnter: () => revealPanel(id),
          onEnterBack: () => revealPanel(id),
        })
      );
    }
  }

  // If the user takes over manually via wheel/touch mid-jump, immediately cancel jump suppression
  const onUserScrollInterrupt = () => {
    if (jumpTargetId) {
      clearProgrammaticJump();
      syncSceneFromScroll();
    }
  };

  const onNativeScroll = () => syncSceneFromScroll();
  const onResize = () => {
    if (resizeTimer !== null) {
      clearTimeout(resizeTimer);
    }
    syncSceneFromScroll();
    resizeTimer = window.setTimeout(() => {
      resizeTimer = null;
      ScrollTrigger.refresh();
      syncSceneFromScroll();
    }, 90);
  };

  window.addEventListener('scroll', onNativeScroll, { passive: true });
  window.addEventListener('resize', onResize, { passive: true });
  window.addEventListener('wheel', onUserScrollInterrupt, { passive: true });
  window.addEventListener('touchstart', onUserScrollInterrupt, { passive: true });

  ScrollTrigger.refresh();
  syncSceneFromScroll();

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      ScrollTrigger.refresh();
      syncSceneFromScroll();
    });
  }

  /**
   * Smoothly scrolls to a target stage id (`hero`, scientist id, `outro`).
   * Suppresses transient skipped-chapter chimes/texture thrashing across long jumps.
   */
  function scrollToSection(stageId, options = {}) {
    const entry = stageById.get(stageId);
    if (!entry) return;

    const currentEntry = stageById.get(currentStageId);
    const distance = currentEntry ? Math.abs(entry.index - currentEntry.index) : 0;
    const duration = reducedMotion ? 0 : (options.duration ?? 1.15);

    clearProgrammaticJump();

    if (distance > 1 && duration > 0) {
      jumpTargetId = stageId;
      if (typeof sceneManager.setProgrammaticJump === 'function') {
        sceneManager.setProgrammaticJump(stageId);
      }
      // Guarantee jump state clears even if browser clamps scroll short of exact top
      jumpFallbackTimer = window.setTimeout(() => {
        clearProgrammaticJump();
        syncSceneFromScroll();
      }, Math.round(duration * 1000) + 260);
    } else {
      sceneManager.preloadForStage(stageId, { pin: true });
    }

    lenis.scrollTo(entry.el, {
      offset: 0,
      duration,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      onComplete: () => {
        if (jumpTargetId === stageId) {
          clearProgrammaticJump();
          activateStage(stageId, { force: stageId !== currentStageId });
        }
        syncSceneFromScroll();
      },
      ...options,
    });
  }

  /**
   * Steps forward (+1) or backward (-1) by one editorial stage for keyboard navigation.
   */
  function stepStage(delta) {
    const entry = stageById.get(currentStageId);
    const currentIdx = entry ? entry.index : 0;
    const nextIdx = clamp(currentIdx + delta, 0, stages.length - 1);
    if (nextIdx !== currentIdx) {
      scrollToSection(stages[nextIdx].id, { duration: 0.95 });
    }
  }

  function getActiveStage() {
    return currentStageId;
  }

  function refresh() {
    ScrollTrigger.refresh();
    syncSceneFromScroll();
  }

  function destroy() {
    clearProgrammaticJump();
    if (settleTimer !== null) {
      clearTimeout(settleTimer);
      settleTimer = null;
    }
    if (resizeTimer !== null) {
      clearTimeout(resizeTimer);
      resizeTimer = null;
    }
    window.removeEventListener('scroll', onNativeScroll);
    window.removeEventListener('resize', onResize);
    window.removeEventListener('wheel', onUserScrollInterrupt);
    window.removeEventListener('touchstart', onUserScrollInterrupt);
    lenis.off('scroll', onLenisScroll);
    gsap.ticker.remove(onGsapTick);
    triggers.forEach((tr) => tr.kill());
    lenis.destroy();
  }

  return {
    lenis,
    scrollToSection,
    stepStage,
    getActiveStage,
    refresh,
    destroy,
  };
}

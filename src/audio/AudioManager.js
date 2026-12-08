/**
 * AudioManager — V2 Cinema-Grade Web Audio Engine for "Evreni Kodlayan Zihinler"
 *
 * Features:
 *  - Decoded AudioBufferSourceNode playback for all 20 native-language scientists
 *  - Cosmos / Oppenheimer documentary vocal chain:
 *      HPF 75Hz -> Warm analog chest body (155Hz +3.5dB) -> Vintage silk WaveShaper
 *      -> Intimate narrator presence (2.8kHz +2.8dB) -> Air polish -> Soft DynamicsCompressor
 *      -> 78% Dry + ~10% Stereo Haas micro-chorus (12ms L/R) + 26% Wet Observatory Reverb (2.4s, 28ms pre-delay)
 *  - Integrated AmbientScore with automatic smooth ducking (0.28 -> 0.09 -> 0.28)
 *    and independent music mute control (setMusicMuted / isMusicMuted)
 *  - Chapter transition harmonic chime (playTransitionCue) & 3D click-ripple shimmer (playInteractionSpark)
 *  - Monotonic playToken sequencing so rapid scroll never overlaps two voices
 *  - Voice-isolated AnalyserNode (fftSize = 256) returning smooth [0, 1] amplitude
 *  - Graceful window.speechSynthesis fallback ONLY if MP3 fetch/decode fails
 */

import { AmbientScore } from './AmbientScore.js';

const FADE_IN_SEC = 0.12;
const FADE_OUT_SEC = 0.25;
const SWITCH_SETTLE_MS = 230;

const VOICE_DRY_MIX = 0.78;
const VOICE_WET_MIX = 0.26;
const VOICE_HAAS_MIX = 0.085; // per side L/R (~10% perceived stereo whisper)

// Resonant D Dorian open-fifth pairs for chapter transitions (Hz)
const TRANSITION_FIFTHS = [
  [293.66, 440.0], // D4 - A4
  [329.63, 493.88], // E4 - B4
  [349.23, 523.25], // F4 - C5
  [392.0, 587.33], // G4 - D5
  [440.0, 659.25], // A4 - E5
  [523.25, 783.99], // C5 - G5
  [587.33, 880.0], // D5 - A5
];

// Angelic D Dorian pentatonic glass harmonics for 3D cosmos clicks (Hz)
const SPARK_SCALE = [
  587.33, // D5
  659.25, // E5
  698.46, // F5
  880.0, // A5
  1046.5, // C6
  1174.66, // D6
  1318.51, // E6
  1567.98, // G6
  1760.0, // A6
];

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class AudioManager {
  /**
   * @param {Array<{id: string, audioUrl: string, quoteOriginal: string, langCode: string}>} scientists
   */
  constructor(scientists = []) {
    this._scientists = Array.isArray(scientists) ? [...scientists] : [];
    this._scientistsById = new Map();
    this._indexById = new Map();
    this._scientists.forEach((s, idx) => {
      if (s && s.id) {
        this._scientistsById.set(s.id, s);
        this._indexById.set(s.id, idx);
      }
    });

    // Public-facing reactive state
    this.unlocked = false;
    this.muted = true;
    this.musicMuted = false;
    this.playingId = null;
    this.isPlaying = false;
    this.lastAutoPlayedId = null;

    // Concurrency & buffer cache
    this._playToken = 0;
    this._buffers = new Map();
    this._pendingLoads = new Map();
    this._listeners = new Set();

    // Web Audio nodes (lazily created on unlock)
    this._ctx = null;
    this._voiceInput = null;
    this._voiceMasterGain = null;
    this._cueBus = null;
    this._voiceConvolver = null;
    this._analyser = null;
    this._timeDataFloat = null;
    this._timeDataByte = null;
    this._haasLfoL = null;
    this._haasLfoR = null;

    // Background score
    this._ambientScore = null;

    // Active playback & cue throttling
    this._activePlayback = null;
    this._pendingPlayId = null;
    this._smoothedAmplitude = 0;
    this._lastTransitionCueAt = -Infinity;
    this._lastSparkAt = -Infinity;

    // SpeechSynthesis fallback state
    this._speechActive = false;
    this._speechStartTime = 0;
  }

  /**
   * Creates/resumes Web AudioContext, sets unlocked = true and muted = false,
   * starts the cinematic AmbientScore (unless musicMuted), preloads initial voices,
   * and notifies listeners.
   */
  async unlock() {
    this.unlocked = true;
    this.muted = false;
    this._ensureAudioGraph();

    if (this._ctx && this._ctx.state === 'suspended') {
      try {
        await this._ctx.resume();
      } catch {
        // Retry inside playScientist if invoked outside user gesture.
      }
    }

    this._setVoiceMasterGain(1.0, 0.04);

    if (this._ambientScore) {
      this._ambientScore.setMuted(this.musicMuted);
      if (!this.musicMuted) {
        this._ambientScore.start();
      }
    }

    this._emitState();

    // Smartly preload the opening 3 scientists first so initial playback has zero contention.
    this._preloadWindowAround(0);
    return true;
  }

  /**
   * Play a scientist's native-language recording with cinema vocal processing
   * and automatic AmbientScore ducking.
   * @param {string} id
   * @param {{ force?: boolean }} [options]
   */
  async playScientist(id, { force = false } = {}) {
    const scientist = this._scientistsById.get(id);
    if (!scientist) return false;

    if (force) {
      if (!this.unlocked) {
        await this.unlock();
      } else if (this.muted) {
        this.muted = false;
        this._setVoiceMasterGain(1.0, 0.05);
        this._emitState();
      }
    } else {
      if (!this.unlocked || this.muted) {
        return false;
      }
      if (
        this.lastAutoPlayedId === id &&
        ((this.isPlaying && this.playingId === id) || this._pendingPlayId === id)
      ) {
        return true;
      }
    }

    // Claim a monotonic sequence token so rapid scroll never overlaps two voices.
    const token = ++this._playToken;
    this.lastAutoPlayedId = id;
    this._pendingPlayId = id;

    const sciIndex = this._indexById.get(id) ?? 0;
    this._ambientScore?.setHarmonicMood(sciIndex);

    // Begin fetching/decoding immediately (concurrently with any fade-out).
    const bufferPromise = this._loadBuffer(scientist).catch((err) => ({ __error: err }));
    this._preloadWindowAround(sciIndex);

    // Smoothly fade out any currently speaking voice before starting the next one.
    const hadActiveAudio = Boolean(this._activePlayback);
    if (hadActiveAudio) {
      this._fadeOutAndStopActive(FADE_OUT_SEC);
    }
    if (this._speechActive) {
      this._cancelSpeechFallback();
    }

    if (hadActiveAudio) {
      await sleep(SWITCH_SETTLE_MS);
      if (token !== this._playToken || this.muted || !this.unlocked) {
        if (this._pendingPlayId === id && token === this._playToken) {
          this._pendingPlayId = null;
        }
        return false;
      }
    }

    this._ensureAudioGraph();
    if (this._ctx && this._ctx.state === 'suspended') {
      try {
        await this._ctx.resume();
      } catch {
        // Fallback handles playback if AudioContext cannot run.
      }
      if (token !== this._playToken || this.muted || !this.unlocked) {
        if (this._pendingPlayId === id && token === this._playToken) {
          this._pendingPlayId = null;
        }
        return false;
      }
    }

    const result = await bufferPromise;
    if (token !== this._playToken || this.muted || !this.unlocked) {
      if (this._pendingPlayId === id && token === this._playToken) {
        this._pendingPlayId = null;
      }
      return false;
    }

    this._pendingPlayId = null;

    if (!result || result.__error || !this._ctx || !this._voiceInput) {
      return this._playSpeechFallback(scientist, token);
    }

    this._startBufferPlayback(scientist.id, result, token);
    return true;
  }

  /**
   * Toggle voice narration mute independently from background music.
   * Muting smoothly fades out and stops active speech and unducks the score.
   * @param {boolean} muted
   */
  setMuted(muted) {
    const nextMuted = Boolean(muted);
    this.muted = nextMuted;

    if (nextMuted) {
      this._playToken++;
      this._pendingPlayId = null;
      this._fadeOutAndStopActive(FADE_OUT_SEC);
      this._cancelSpeechFallback();
      this._setVoiceMasterGain(0.0001, 0.14);
      this.playingId = null;
      this.isPlaying = false;
      this.lastAutoPlayedId = null;
      this._smoothedAmplitude = 0;
      this._ambientScore?.setDucked(false);
    } else {
      if (!this.unlocked) {
        this.unlocked = true;
        this._ensureAudioGraph();
        if (this._ambientScore && !this.musicMuted) {
          this._ambientScore.start();
        }
      }
      if (this._ctx && this._ctx.state === 'suspended') {
        this._ctx.resume().catch(() => {});
      }
      this._setVoiceMasterGain(1.0, 0.08);
    }

    this._emitState();
  }

  /**
   * Independently toggle the cinematic ambient background score.
   * @param {boolean} muted
   */
  setMusicMuted(muted) {
    const nextMusicMuted = Boolean(muted);
    this.musicMuted = nextMusicMuted;

    if (!nextMusicMuted && !this.unlocked) {
      this.unlocked = true;
      this._ensureAudioGraph();
    }

    if (this._ctx && this._ctx.state === 'suspended' && !nextMusicMuted) {
      this._ctx.resume().catch(() => {});
    }

    if (this._ambientScore) {
      this._ambientScore.setMuted(nextMusicMuted);
      if (!nextMusicMuted && this.unlocked) {
        this._ambientScore.start();
      }
    }

    this._emitState();
  }

  /**
   * Smoothly fades out and stops active voice narration (unducks AmbientScore).
   */
  stop() {
    this._playToken++;
    this._pendingPlayId = null;
    this._fadeOutAndStopActive(FADE_OUT_SEC);
    this._cancelSpeechFallback();
    this.playingId = null;
    this.isPlaying = false;
    this.lastAutoPlayedId = null;
    this._smoothedAmplitude = 0;
    this._ambientScore?.setDucked(false);
    this._emitState();
  }

  /**
   * Plays a delicate glass/harp open-fifth harmonic chime on chapter transition.
   * @param {number} [accentIndex=0]
   */
  playTransitionCue(accentIndex = 0) {
    if (!this.unlocked || (this.muted && this.musicMuted)) return;
    if (!this._ctx || !this._cueBus || this._ctx.state !== 'running') return;

    const nowMs = performance.now();
    if (nowMs - this._lastTransitionCueAt < 260) return;
    this._lastTransitionCueAt = nowMs;

    const idx = Math.abs(Math.floor(Number(accentIndex) || 0)) % TRANSITION_FIFTHS.length;
    const [root, fifth] = TRANSITION_FIFTHS[idx];
    const ctx = this._ctx;
    const now = ctx.currentTime + 0.01;

    const tones = [
      { freq: root, type: 'sine', gain: 0.044, decay: 1.75 },
      { freq: fifth, type: 'sine', gain: 0.036, decay: 1.95 },
      { freq: root * 2, type: 'triangle', gain: 0.014, decay: 1.1 },
    ];

    tones.forEach((t, i) => {
      const osc = ctx.createOscillator();
      osc.type = t.type;
      osc.frequency.setValueAtTime(t.freq, now + i * 0.035);

      const env = ctx.createGain();
      const tStart = now + i * 0.035;
      env.gain.setValueAtTime(0.0001, tStart);
      env.gain.linearRampToValueAtTime(t.gain, tStart + 0.065);
      env.gain.exponentialRampToValueAtTime(0.0001, tStart + t.decay);

      osc.connect(env);
      env.connect(this._cueBus);

      osc.onended = () => {
        try {
          osc.disconnect();
          env.disconnect();
        } catch {
          // Ignore already-disconnected.
        }
      };

      osc.start(tStart);
      osc.stop(tStart + t.decay + 0.05);
    });
  }

  /**
   * Plays a delicate pentatonic glass harmonic shimmer when clicking the 3D cosmos.
   * @param {number} [xRatio=0.5] Horizontal viewport click position in [0, 1]
   */
  playInteractionSpark(xRatio = 0.5) {
    if (!this.unlocked || (this.muted && this.musicMuted)) return;
    if (!this._ctx || !this._cueBus || this._ctx.state !== 'running') return;

    const nowMs = performance.now();
    if (nowMs - this._lastSparkAt < 75) return;
    this._lastSparkAt = nowMs;

    const clamped = Math.max(0, Math.min(1, Number.isFinite(xRatio) ? xRatio : 0.5));
    const scaleIdx = Math.min(SPARK_SCALE.length - 1, Math.floor(clamped * SPARK_SCALE.length));
    const freq = SPARK_SCALE[scaleIdx];
    const panVal = (clamped * 2 - 1) * 0.62;

    const ctx = this._ctx;
    const now = ctx.currentTime + 0.005;

    const panner =
      typeof ctx.createStereoPanner === 'function' ? ctx.createStereoPanner() : ctx.createGain();
    if ('pan' in panner) {
      panner.pan.value = panVal;
    }
    panner.connect(this._cueBus);

    const partials = [
      { mult: 1.0, gain: 0.062, decay: 1.35 },
      { mult: 2.0, gain: 0.018, decay: 0.65 },
      { mult: 3.0, gain: 0.006, decay: 0.28 },
    ];

    partials.forEach((p, idx) => {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq * p.mult, now);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(p.gain, now + 0.014);
      env.gain.exponentialRampToValueAtTime(0.0001, now + p.decay);

      osc.connect(env);
      env.connect(panner);

      osc.onended = () => {
        try {
          osc.disconnect();
          env.disconnect();
          if (idx === 0) panner.disconnect();
        } catch {
          // Ignore already-disconnected.
        }
      };

      osc.start(now);
      osc.stop(now + p.decay + 0.05);
    });
  }

  /**
   * Returns 0 when not speaking, or a smoothed [0, 1] vocal amplitude while speaking.
   * Zero allocations per frame.
   */
  getAmplitude() {
    if (!this.isPlaying || this.muted) {
      this._smoothedAmplitude = 0;
      return 0;
    }

    if (this._speechActive) {
      const elapsed = (performance.now() - this._speechStartTime) * 0.001;
      const synthetic =
        0.28 +
        0.16 * Math.sin(elapsed * 9.5) +
        0.10 * Math.sin(elapsed * 17.3) +
        0.07 * Math.cos(elapsed * 5.2);
      const target = Math.max(0.08, Math.min(0.68, synthetic));
      this._smoothedAmplitude += (target - this._smoothedAmplitude) * 0.2;
      return this._smoothedAmplitude;
    }

    if (!this._analyser) {
      return 0;
    }

    let sumSq = 0;
    let peak = 0;

    if (typeof this._analyser.getFloatTimeDomainData === 'function' && this._timeDataFloat) {
      this._analyser.getFloatTimeDomainData(this._timeDataFloat);
      const len = this._timeDataFloat.length;
      for (let i = 0; i < len; i++) {
        const sample = this._timeDataFloat[i];
        const abs = sample < 0 ? -sample : sample;
        if (abs > peak) peak = abs;
        sumSq += sample * sample;
      }
      const rms = Math.sqrt(sumSq / len);
      const raw = Math.min(1, rms * 3.3 + peak * 0.34);
      const smoothing = raw > this._smoothedAmplitude ? 0.36 : 0.14;
      this._smoothedAmplitude += (raw - this._smoothedAmplitude) * smoothing;
      return this._smoothedAmplitude < 0.004 ? 0 : this._smoothedAmplitude;
    }

    if (this._timeDataByte) {
      this._analyser.getByteTimeDomainData(this._timeDataByte);
      const len = this._timeDataByte.length;
      for (let i = 0; i < len; i++) {
        const sample = (this._timeDataByte[i] - 128) / 128;
        const abs = sample < 0 ? -sample : sample;
        if (abs > peak) peak = abs;
        sumSq += sample * sample;
      }
      const rms = Math.sqrt(sumSq / len);
      const raw = Math.min(1, rms * 3.3 + peak * 0.34);
      const smoothing = raw > this._smoothedAmplitude ? 0.36 : 0.14;
      this._smoothedAmplitude += (raw - this._smoothedAmplitude) * smoothing;
      return this._smoothedAmplitude < 0.004 ? 0 : this._smoothedAmplitude;
    }

    return 0;
  }

  isUnlocked() {
    return this.unlocked;
  }

  isMuted() {
    return this.muted;
  }

  isMusicMuted() {
    return this.musicMuted;
  }

  getPlayingId() {
    return this.playingId;
  }

  isCurrentlyPlaying() {
    return this.isPlaying;
  }

  /**
   * Register a listener notified with { unlocked, muted, musicMuted, playingId, isPlaying }.
   * Returns an unsubscribe function.
   */
  onStateChange(cb) {
    if (typeof cb !== 'function') {
      return () => {};
    }
    this._listeners.add(cb);
    return () => {
      this._listeners.delete(cb);
    };
  }

  /**
   * Cleanly releases audio resources, ambient score, LFOs, and listeners.
   */
  destroy() {
    this.stop();
    this._listeners.clear();

    if (this._ambientScore) {
      this._ambientScore.destroy();
      this._ambientScore = null;
    }

    [this._haasLfoL, this._haasLfoR].forEach((lfo) => {
      if (!lfo) return;
      try {
        lfo.stop();
        lfo.disconnect();
      } catch {
        // Ignore already-stopped LFO.
      }
    });
    this._haasLfoL = null;
    this._haasLfoR = null;

    if (this._ctx && this._ctx.state !== 'closed') {
      this._ctx.close().catch(() => {});
    }
    this._ctx = null;
  }

  /* --------------------------------------------------------------------------
   * Internal Cinema Vocal Processing Graph & Buffer Management
   * -------------------------------------------------------------------------- */

  _ensureAudioGraph() {
    if (this._ctx) return;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this._ctx = ctx;

    // Input bus receiving per-utterance GainNodes
    const voiceInput = ctx.createGain();
    voiceInput.gain.value = 1.0;

    // 1. Sub-rumble HPF (keeps 155Hz chest body clean without mud)
    const highPass = ctx.createBiquadFilter();
    highPass.type = 'highpass';
    highPass.frequency.value = 75;
    highPass.Q.value = 0.7;

    // 2. Warm analog chest body (+3.5 dB at 155 Hz)
    const chestBody = ctx.createBiquadFilter();
    chestBody.type = 'lowshelf';
    chestBody.frequency.value = 155;
    chestBody.gain.value = 3.5;

    // 3. Vintage silk analog warmth (ultra-gentle soft-clip WaveShaper)
    const silkWarmth = ctx.createWaveShaper();
    silkWarmth.curve = this._createSilkWarmthCurve(1024, 1.35);
    silkWarmth.oversample = '2x';

    // 4. Intimate narrator presence (+2.8 dB at 2.8 kHz)
    const presenceFilter = ctx.createBiquadFilter();
    presenceFilter.type = 'peaking';
    presenceFilter.frequency.value = 2800;
    presenceFilter.Q.value = 1.05;
    presenceFilter.gain.value = 2.8;

    // 5. Gentle top-end sibilance polish
    const airPolish = ctx.createBiquadFilter();
    airPolish.type = 'highshelf';
    airPolish.frequency.value = 8800;
    airPolish.gain.value = -1.0;

    // 6. Smooth broadcast/cinema dynamics compressor
    const voiceComp = ctx.createDynamicsCompressor();
    voiceComp.threshold.value = -18;
    voiceComp.knee.value = 18;
    voiceComp.ratio.value = 2.8;
    voiceComp.attack.value = 0.012;
    voiceComp.release.value = 0.18;

    // Voice summing bus before master & analyser
    const voiceMix = ctx.createGain();
    voiceMix.gain.value = 1.0;

    // (a) Direct dry narrator signal (78%)
    const dryGain = ctx.createGain();
    dryGain.gain.value = VOICE_DRY_MIX;

    // (b) Subtle stereo Haas micro-chorus widening (~12ms L/R whisper at ~10% mix)
    const haasDelayL = ctx.createDelay(0.05);
    haasDelayL.delayTime.value = 0.0095;
    const haasDelayR = ctx.createDelay(0.05);
    haasDelayR.delayTime.value = 0.0145;

    const haasLfoL = ctx.createOscillator();
    haasLfoL.type = 'sine';
    haasLfoL.frequency.value = 0.34;
    const haasDepthL = ctx.createGain();
    haasDepthL.gain.value = 0.0011;
    haasLfoL.connect(haasDepthL);
    haasDepthL.connect(haasDelayL.delayTime);
    haasLfoL.start();

    const haasLfoR = ctx.createOscillator();
    haasLfoR.type = 'sine';
    haasLfoR.frequency.value = 0.43;
    const haasDepthR = ctx.createGain();
    haasDepthR.gain.value = 0.0013;
    haasLfoR.connect(haasDepthR);
    haasDepthR.connect(haasDelayR.delayTime);
    haasLfoR.start();

    const haasFilter = ctx.createBiquadFilter();
    haasFilter.type = 'bandpass';
    haasFilter.frequency.value = 1600;
    haasFilter.Q.value = 0.55;

    const haasPanL =
      typeof ctx.createStereoPanner === 'function' ? ctx.createStereoPanner() : ctx.createGain();
    if ('pan' in haasPanL) haasPanL.pan.value = -0.78;

    const haasPanR =
      typeof ctx.createStereoPanner === 'function' ? ctx.createStereoPanner() : ctx.createGain();
    if ('pan' in haasPanR) haasPanR.pan.value = 0.78;

    const haasGainL = ctx.createGain();
    haasGainL.gain.value = VOICE_HAAS_MIX;
    const haasGainR = ctx.createGain();
    haasGainR.gain.value = VOICE_HAAS_MIX;

    // (c) Stereo Observatory / Grand Hall Reverb (2.4s dark-gold tail, 28ms pre-delay, 26% wet)
    const voiceConvolver = ctx.createConvolver();
    voiceConvolver.normalize = true;
    voiceConvolver.buffer = this._createObservatoryImpulseResponse(ctx, 2.4, 2.8, 0.028);

    // Abbey Road reverb high-pass: keeps the lush 2.4s tail golden & crystal-clear, never muddy
    const reverbLowCut = ctx.createBiquadFilter();
    reverbLowCut.type = 'highpass';
    reverbLowCut.frequency.value = 185;
    reverbLowCut.Q.value = 0.7;

    const wetGain = ctx.createGain();
    wetGain.gain.value = VOICE_WET_MIX;

    // Master voice gain + AnalyserNode (fftSize = 256, isolated to speech)
    const voiceMasterGain = ctx.createGain();
    voiceMasterGain.gain.value = this.muted ? 0.0001 : 1.0;

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.72;

    // Delicate FX cue bus (transition chimes & click-ripple cosmic sparks)
    // Routed directly to output + subtle send into the observatory reverb so cues stay independent of voice mute
    const cueBus = ctx.createGain();
    cueBus.gain.value = 1.0;
    const cueDry = ctx.createGain();
    cueDry.gain.value = 0.62;
    const cueWetSend = ctx.createGain();
    cueWetSend.gain.value = 0.55;
    const cueWetOut = ctx.createGain();
    cueWetOut.gain.value = 0.45;

    const cueConvolver = ctx.createConvolver();
    cueConvolver.normalize = true;
    cueConvolver.buffer = voiceConvolver.buffer;

    cueBus.connect(cueDry);
    cueDry.connect(ctx.destination);
    cueBus.connect(cueWetSend);
    cueWetSend.connect(cueConvolver);
    cueConvolver.connect(cueWetOut);
    cueWetOut.connect(ctx.destination);

    // Wire voice chain
    voiceInput.connect(highPass);
    highPass.connect(chestBody);
    chestBody.connect(silkWarmth);
    silkWarmth.connect(presenceFilter);
    presenceFilter.connect(airPolish);
    airPolish.connect(voiceComp);

    voiceComp.connect(dryGain);
    dryGain.connect(voiceMix);

    voiceComp.connect(haasFilter);
    haasFilter.connect(haasDelayL);
    haasFilter.connect(haasDelayR);
    haasDelayL.connect(haasPanL);
    haasDelayR.connect(haasPanR);
    haasPanL.connect(haasGainL);
    haasPanR.connect(haasGainR);
    haasGainL.connect(voiceMix);
    haasGainR.connect(voiceMix);

    voiceComp.connect(voiceConvolver);
    voiceConvolver.connect(reverbLowCut);
    reverbLowCut.connect(wetGain);
    wetGain.connect(voiceMix);

    voiceMix.connect(voiceMasterGain);
    voiceMasterGain.connect(analyser);
    analyser.connect(ctx.destination);

    this._voiceInput = voiceInput;
    this._voiceMasterGain = voiceMasterGain;
    this._voiceConvolver = voiceConvolver;
    this._cueBus = cueBus;
    this._analyser = analyser;
    this._timeDataFloat = new Float32Array(analyser.fftSize);
    this._timeDataByte = new Uint8Array(analyser.fftSize);
    this._haasLfoL = haasLfoL;
    this._haasLfoR = haasLfoR;

    // Instantiate the integrated generative AmbientScore sharing this AudioContext
    this._ambientScore = new AmbientScore(ctx);
    this._ambientScore.setMuted(this.musicMuted);
  }

  /**
   * Ultra-gentle analog soft-clipping transfer curve (vintage tube/tape silk).
   */
  _createSilkWarmthCurve(samples = 1024, drive = 1.35) {
    const curve = new Float32Array(samples);
    const norm = Math.tanh(drive);
    for (let i = 0; i < samples; i++) {
      const x = (i * 2) / (samples - 1) - 1;
      curve[i] = Math.tanh(x * drive) / norm;
    }
    return curve;
  }

  /**
   * Sculpted 2.4s dark-gold stereo observatory/hall impulse response with 28ms pre-delay.
   * Keeps direct speech consonants razor-sharp while trailing a cinematic spatial halo.
   */
  _createObservatoryImpulseResponse(ctx, durationSec = 2.4, decay = 2.8, preDelaySec = 0.028) {
    const sampleRate = ctx.sampleRate;
    const length = Math.max(1, Math.floor(sampleRate * durationSec));
    const preDelaySamples = Math.floor(sampleRate * preDelaySec);
    const impulse = ctx.createBuffer(2, length, sampleRate);

    let seed = 421337;
    const nextRand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return (seed / 0xffffffff) * 2 - 1;
    };

    for (let ch = 0; ch < 2; ch++) {
      const channelData = impulse.getChannelData(ch);
      let lp1 = 0;
      let lp2 = 0;

      for (let i = 0; i < length; i++) {
        if (i < preDelaySamples) {
          channelData[i] = 0;
          continue;
        }
        const elapsed = i - preDelaySamples;
        const t = elapsed / Math.max(1, length - preDelaySamples);
        const swell = Math.min(1, elapsed / (sampleRate * 0.035));
        const envelope = swell * Math.pow(1 - t, decay);
        const white = nextRand();

        // Warm dark-gold low-pass damping that deepens softly as the tail decays
        const damp = 0.64 + t * 0.22;
        lp1 = lp1 * damp + white * (1 - damp);
        lp2 = lp2 * 0.52 + lp1 * 0.48;
        channelData[i] = lp2 * envelope;
      }

      // Subtle distinct stereo early reflections (grand stone/wood observatory dome)
      const earlyTaps =
        ch === 0
          ? [
              [0.031, 0.24],
              [0.047, -0.17],
              [0.071, 0.12],
            ]
          : [
              [0.035, -0.22],
              [0.053, 0.16],
              [0.079, -0.11],
            ];
      for (const [tapSec, amp] of earlyTaps) {
        const idx = Math.floor(tapSec * sampleRate);
        if (idx < length) {
          channelData[idx] += amp;
        }
      }
    }

    return impulse;
  }

  _setVoiceMasterGain(target, rampSec = 0.08) {
    if (!this._ctx || !this._voiceMasterGain) return;
    const now = this._ctx.currentTime;
    const param = this._voiceMasterGain.gain;
    param.cancelScheduledValues(now);
    param.setValueAtTime(Math.max(0.0001, param.value), now);
    param.linearRampToValueAtTime(target, now + rampSec);
  }

  /**
   * Smart sliding-window preloader for 20 scientists (prevents 20 concurrent downloads at once
   * while guaranteeing adjacent scroll steps are already decoded in memory).
   */
  _preloadWindowAround(centerIndex) {
    if (!this._ctx || this._scientists.length === 0) return;
    const offsets = [0, 1, 2, -1];
    for (const offset of offsets) {
      const idx = centerIndex + offset;
      if (idx < 0 || idx >= this._scientists.length) continue;
      const s = this._scientists[idx];
      if (!s || !s.id || !s.audioUrl) continue;
      if (this._buffers.has(s.id) || this._pendingLoads.has(s.id)) continue;
      this._loadBuffer(s).catch(() => {
        // Silent during background prefetch; active playback handles fallback if needed.
      });
    }
  }

  async _loadBuffer(scientist) {
    if (this._buffers.has(scientist.id)) {
      return this._buffers.get(scientist.id);
    }
    if (this._pendingLoads.has(scientist.id)) {
      return this._pendingLoads.get(scientist.id);
    }

    this._ensureAudioGraph();
    if (!this._ctx) {
      throw new Error('Web Audio API unavailable');
    }

    const loadPromise = (async () => {
      const response = await fetch(scientist.audioUrl);
      if (!response.ok) {
        throw new Error(`Failed to fetch ${scientist.audioUrl} (HTTP ${response.status})`);
      }
      const arrayBuffer = await response.arrayBuffer();
      const decoded = await this._ctx.decodeAudioData(arrayBuffer.slice(0));
      this._buffers.set(scientist.id, decoded);
      return decoded;
    })();

    this._pendingLoads.set(scientist.id, loadPromise);
    try {
      return await loadPromise;
    } finally {
      this._pendingLoads.delete(scientist.id);
    }
  }

  _startBufferPlayback(id, audioBuffer, token) {
    const ctx = this._ctx;
    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;

    const voiceGain = ctx.createGain();
    const now = ctx.currentTime;

    // Click-free smooth fade-in (120ms)
    voiceGain.gain.setValueAtTime(0.0001, now);
    voiceGain.gain.linearRampToValueAtTime(1.0, now + FADE_IN_SEC);

    source.connect(voiceGain);
    voiceGain.connect(this._voiceInput);

    const playback = { id, source, voiceGain, token, stopped: false };
    this._activePlayback = playback;
    this.playingId = id;
    this.isPlaying = true;
    this._ambientScore?.setDucked(true);
    this._emitState();

    source.onended = () => {
      try {
        source.disconnect();
        voiceGain.disconnect();
      } catch {
        // Already disconnected.
      }
      if (this._activePlayback === playback) {
        this._activePlayback = null;
        this.playingId = null;
        this.isPlaying = false;
        this._smoothedAmplitude = 0;
        this._ambientScore?.setDucked(false);
        this._emitState();
      }
    };

    source.start(now);
  }

  _fadeOutAndStopActive(fadeSec = FADE_OUT_SEC) {
    const playback = this._activePlayback;
    if (!playback || playback.stopped) return;

    playback.stopped = true;
    this._activePlayback = null;

    if (!this._ctx) return;

    const now = this._ctx.currentTime;
    const { source, voiceGain } = playback;

    if (this._ctx.state !== 'running') {
      try {
        source.stop();
        source.disconnect();
        voiceGain.disconnect();
      } catch {
        // Ignore already-stopped source errors.
      }
      return;
    }

    try {
      const param = voiceGain.gain;
      param.cancelScheduledValues(now);
      param.setValueAtTime(Math.max(0.0001, param.value), now);
      param.linearRampToValueAtTime(0.0001, now + fadeSec);
      source.stop(now + fadeSec + 0.025);
    } catch {
      try {
        source.stop();
        source.disconnect();
        voiceGain.disconnect();
      } catch {
        // Ignore already-stopped source errors.
      }
    }
  }

  _playSpeechFallback(scientist, token) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      return false;
    }

    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(scientist.quoteOriginal || '');
      utterance.lang = scientist.langCode || 'en-GB';
      utterance.rate = 0.88;
      utterance.pitch = 0.92;

      utterance.onstart = () => {
        if (token !== this._playToken || this.muted) return;
        this._speechActive = true;
        this._speechStartTime = performance.now();
        this.playingId = scientist.id;
        this.isPlaying = true;
        this._ambientScore?.setDucked(true);
        this._emitState();
      };

      const finish = () => {
        if (token !== this._playToken) return;
        this._speechActive = false;
        this.playingId = null;
        this.isPlaying = false;
        this._smoothedAmplitude = 0;
        this._ambientScore?.setDucked(false);
        this._emitState();
      };

      utterance.onend = finish;
      utterance.onerror = finish;

      this._speechActive = true;
      this._speechStartTime = performance.now();
      this.playingId = scientist.id;
      this.isPlaying = true;
      this._ambientScore?.setDucked(true);
      this._emitState();

      window.speechSynthesis.speak(utterance);
      return true;
    } catch {
      return false;
    }
  }

  _cancelSpeechFallback() {
    this._speechActive = false;
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore synthesis cancel errors.
      }
    }
  }

  _emitState() {
    const snapshot = {
      unlocked: this.unlocked,
      muted: this.muted,
      musicMuted: this.musicMuted,
      playingId: this.playingId,
      isPlaying: this.isPlaying,
    };
    for (const cb of this._listeners) {
      try {
        cb(snapshot);
      } catch {
        // Isolate listener exceptions from audio engine stability.
      }
    }
  }
}

export default AudioManager;

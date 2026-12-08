/**
 * AmbientScore — Generative Web Audio Cinematic Background Score
 * Inspired by Hans Zimmer's Interstellar & Cosmos museum soundtracks.
 *
 * Architecture:
 *  - Warm detuned analog low-passed string/cello pad voices cycling softly
 *    through a D Dorian / A minor harmonic progression (Dm9 -> Fmaj9 -> Cadd9 -> Am9)
 *  - Deep sub-octave cello pedal anchoring the cosmic atmosphere
 *  - Sparse, reverb-drenched felt-piano / celesta melodic notes & soft fifths
 *  - Slow LFO breathing low-pass filter (850 Hz <-> 1550 Hz)
 *  - Dedicated 4.4s dark-gold stereo hall ConvolverNode + soft stereo echo
 *  - Smooth automatic ducking (0.28 -> 0.09 over 0.45s; 0.09 -> 0.28 over 1.1s)
 *  - Independent music mute control (click-free fade + timer pause when muted)
 */

const BASE_LEVEL = 0.28;
const DUCKED_LEVEL = 0.09;
const DUCK_DOWN_SEC = 0.45;
const DUCK_UP_SEC = 1.1;
const MUTE_FADE_SEC = 0.35;
const START_FADE_SEC = 1.6;

// D Dorian / A Minor lush cinema chord progression (Hz)
const CHORD_PROGRESSION = [
  {
    name: 'Dm9',
    bass: 73.42, // D2
    pad: [146.83, 220.0, 261.63, 329.63, 349.23], // D3, A3, C4, E4, F4
    melody: [293.66, 329.63, 349.23, 440.0, 523.25, 587.33, 659.25, 880.0],
  },
  {
    name: 'Fmaj9',
    bass: 87.31, // F2
    pad: [174.61, 220.0, 261.63, 329.63, 392.0], // F3, A3, C4, E4, G4
    melody: [349.23, 392.0, 440.0, 523.25, 659.25, 783.99, 880.0],
  },
  {
    name: 'Cadd9',
    bass: 65.41, // C2
    pad: [130.81, 196.0, 246.94, 293.66, 329.63], // C3, G3, B3, D4, E4
    melody: [293.66, 329.63, 392.0, 493.88, 523.25, 587.33, 659.25, 783.99],
  },
  {
    name: 'Am9',
    bass: 55.0, // A1
    pad: [110.0, 164.81, 246.94, 261.63, 329.63], // A2, E3, B3, C4, E4
    melody: [261.63, 293.66, 329.63, 392.0, 440.0, 493.88, 587.33, 659.25],
  },
];

export class AmbientScore {
  /**
   * @param {AudioContext} audioContext
   */
  constructor(audioContext) {
    this._ctx = audioContext;
    this._running = false;
    this._muted = false;
    this._ducked = false;
    this._chordIndex = 0;
    this._noteStep = 0;

    this._chordTimer = null;
    this._melodyTimer = null;
    this._activeVoices = new Set();

    // Audio nodes built lazily on start()
    this._built = false;
    this._padBus = null;
    this._melodyBus = null;
    this._breathFilter = null;
    this._lfo = null;
    this._lfoDepth = null;
    this._reverb = null;
    this._duckGain = null;
    this._muteGain = null;
    this._masterComp = null;
  }

  /**
   * Starts the generative cinematic ambient score with a velvety fade-in.
   */
  start() {
    if (!this._ctx || this._ctx.state === 'closed') return;
    this._ensureGraph();

    if (this._running) {
      if (!this._muted) {
        this._rampMute(1.0, MUTE_FADE_SEC);
        this._ensureSchedulers();
      }
      return;
    }

    this._running = true;
    const now = this._ctx.currentTime;
    const targetDuck = this._ducked ? DUCKED_LEVEL : BASE_LEVEL;
    this._duckGain.gain.cancelScheduledValues(now);
    this._duckGain.gain.setValueAtTime(targetDuck, now);

    if (!this._muted) {
      this._muteGain.gain.cancelScheduledValues(now);
      this._muteGain.gain.setValueAtTime(0.0001, now);
      this._muteGain.gain.linearRampToValueAtTime(1.0, now + START_FADE_SEC);
      this._triggerChordBloom(CHORD_PROGRESSION[this._chordIndex], true);
      this._scheduleNextChord();
      this._scheduleNextMelody(1400);
    } else {
      this._muteGain.gain.cancelScheduledValues(now);
      this._muteGain.gain.setValueAtTime(0.0001, now);
    }
  }

  /**
   * Smoothly fades out and stops all scheduled pads and notes.
   */
  stop() {
    this._running = false;
    this._clearTimers();
    if (this._built && this._ctx && this._ctx.state !== 'closed') {
      this._rampMute(0.0001, MUTE_FADE_SEC);
    }
    this._releaseActiveVoices(MUTE_FADE_SEC);
  }

  /**
   * Independently mute or unmute the ambient background score.
   * @param {boolean} muted
   */
  setMuted(muted) {
    const nextMuted = Boolean(muted);
    this._muted = nextMuted;

    if (!this._built || !this._ctx || this._ctx.state === 'closed') {
      return;
    }

    if (nextMuted) {
      this._clearTimers();
      this._rampMute(0.0001, MUTE_FADE_SEC);
      this._releaseActiveVoices(MUTE_FADE_SEC + 0.05);
    } else {
      if (!this._running) {
        this.start();
        return;
      }
      this._rampMute(1.0, 0.7);
      this._triggerChordBloom(CHORD_PROGRESSION[this._chordIndex], true);
      this._ensureSchedulers();
    }
  }

  isMuted() {
    return this._muted;
  }

  isRunning() {
    return this._running && !this._muted;
  }

  /**
   * Smoothly ducks the music underneath narration (0.28 -> 0.09 over 0.45s)
   * and swells it gently back up after narration ends (0.09 -> 0.28 over 1.1s).
   * @param {boolean} ducked
   */
  setDucked(ducked) {
    const nextDucked = Boolean(ducked);
    if (this._ducked === nextDucked && this._built) return;
    this._ducked = nextDucked;

    if (!this._built || !this._ctx || this._ctx.state === 'closed') return;

    const now = this._ctx.currentTime;
    const param = this._duckGain.gain;
    const target = nextDucked ? DUCKED_LEVEL : BASE_LEVEL;
    const duration = nextDucked ? DUCK_DOWN_SEC : DUCK_UP_SEC;

    param.cancelScheduledValues(now);
    param.setValueAtTime(Math.max(0.0001, param.value), now);
    param.linearRampToValueAtTime(target, now + duration);
  }

  /**
   * Nudges the harmonic phase subtly when navigating across historical eras.
   * @param {number} index
   */
  setHarmonicMood(index) {
    if (typeof index !== 'number' || Number.isNaN(index)) return;
    this._noteStep = Math.abs(Math.floor(index)) * 3;
  }

  /**
   * Permanently tears down timers, LFO, and graph references.
   */
  destroy() {
    this.stop();
    if (this._lfo) {
      try {
        this._lfo.stop();
        this._lfo.disconnect();
      } catch {
        // Ignore already-stopped LFO.
      }
      this._lfo = null;
    }
    this._built = false;
  }

  /* --------------------------------------------------------------------------
   * Internal Graph & Generative Synthesis
   * -------------------------------------------------------------------------- */

  _ensureGraph() {
    if (this._built || !this._ctx) return;
    const ctx = this._ctx;

    // Pad bus -> breathing low-pass filter (slow LFO 900 Hz <-> 1550 Hz)
    const padBus = ctx.createGain();
    padBus.gain.value = 0.72;

    const breathFilter = ctx.createBiquadFilter();
    breathFilter.type = 'lowpass';
    breathFilter.frequency.value = 1180;
    breathFilter.Q.value = 1.15;

    // Gentle LFO breathing the filter cutoff over a ~23-second cosmic tide
    const lfo = ctx.createOscillator();
    lfo.type = 'sine';
    lfo.frequency.value = 0.043;
    const lfoDepth = ctx.createGain();
    lfoDepth.gain.value = 340; // sweeps ~840 Hz <-> 1520 Hz
    lfo.connect(lfoDepth);
    lfoDepth.connect(breathFilter.frequency);
    lfo.start();

    // Melody bus (felt piano / celesta)
    const melodyBus = ctx.createGain();
    melodyBus.gain.value = 0.85;

    // Soft stereo floating delay for felt-piano / celesta echoes
    const delayL = ctx.createDelay(1.2);
    delayL.delayTime.value = 0.44;
    const delayR = ctx.createDelay(1.2);
    delayR.delayTime.value = 0.66;

    const delayFilterL = ctx.createBiquadFilter();
    delayFilterL.type = 'lowpass';
    delayFilterL.frequency.value = 1150;
    const delayFilterR = ctx.createBiquadFilter();
    delayFilterR.type = 'lowpass';
    delayFilterR.frequency.value = 1050;

    const feedbackL = ctx.createGain();
    feedbackL.gain.value = 0.22;
    const feedbackR = ctx.createGain();
    feedbackR.gain.value = 0.20;

    const panL = this._createPanner(ctx, -0.58);
    const panR = this._createPanner(ctx, 0.58);
    const delayReturnGain = ctx.createGain();
    delayReturnGain.gain.value = 0.24;

    melodyBus.connect(delayL);
    melodyBus.connect(delayR);
    delayL.connect(delayFilterL);
    delayR.connect(delayFilterR);
    delayFilterL.connect(feedbackL);
    feedbackL.connect(delayR); // gentle ping-pong cross-echo
    delayFilterR.connect(feedbackR);
    feedbackR.connect(delayL);
    delayFilterL.connect(panL);
    delayFilterR.connect(panR);
    panL.connect(delayReturnGain);
    panR.connect(delayReturnGain);

    // Lush 4.4s stereo cosmic cathedral reverb
    const reverb = ctx.createConvolver();
    reverb.normalize = true;
    reverb.buffer = this._createCosmicHallIR(ctx, 4.4, 2.35);

    const reverbHighPass = ctx.createBiquadFilter();
    reverbHighPass.type = 'highpass';
    reverbHighPass.frequency.value = 120;

    const padDry = ctx.createGain();
    padDry.gain.value = 0.55;
    const padWet = ctx.createGain();
    padWet.gain.value = 0.52;

    const melodyDry = ctx.createGain();
    melodyDry.gain.value = 0.54;
    const melodyWet = ctx.createGain();
    melodyWet.gain.value = 0.56;

    // Master stage: warm polish -> gentle compressor -> duckGain -> muteGain -> destination
    const mixSum = ctx.createGain();
    mixSum.gain.value = 1.0;

    const warmRollOff = ctx.createBiquadFilter();
    warmRollOff.type = 'lowpass';
    warmRollOff.frequency.value = 3400;
    warmRollOff.Q.value = 0.6;

    const masterComp = ctx.createDynamicsCompressor();
    masterComp.threshold.value = -16;
    masterComp.knee.value = 20;
    masterComp.ratio.value = 2.4;
    masterComp.attack.value = 0.03;
    masterComp.release.value = 0.35;

    const duckGain = ctx.createGain();
    duckGain.gain.value = this._ducked ? DUCKED_LEVEL : BASE_LEVEL;

    const muteGain = ctx.createGain();
    muteGain.gain.value = 0.0001;

    // Wire everything cleanly
    padBus.connect(breathFilter);
    breathFilter.connect(padDry);
    breathFilter.connect(padWet);
    padDry.connect(mixSum);
    padWet.connect(reverb);

    melodyBus.connect(melodyDry);
    melodyBus.connect(melodyWet);
    melodyDry.connect(mixSum);
    melodyWet.connect(reverb);
    delayReturnGain.connect(reverb);
    delayReturnGain.connect(mixSum);

    reverb.connect(reverbHighPass);
    reverbHighPass.connect(mixSum);

    mixSum.connect(warmRollOff);
    warmRollOff.connect(masterComp);
    masterComp.connect(duckGain);
    duckGain.connect(muteGain);
    muteGain.connect(ctx.destination);

    this._padBus = padBus;
    this._melodyBus = melodyBus;
    this._breathFilter = breathFilter;
    this._lfo = lfo;
    this._lfoDepth = lfoDepth;
    this._reverb = reverb;
    this._duckGain = duckGain;
    this._muteGain = muteGain;
    this._masterComp = masterComp;
    this._built = true;
  }

  _createPanner(ctx, panValue) {
    if (typeof ctx.createStereoPanner === 'function') {
      const p = ctx.createStereoPanner();
      p.pan.value = panValue;
      return p;
    }
    const g = ctx.createGain();
    g.gain.value = 1.0;
    return g;
  }

  _createCosmicHallIR(ctx, durationSec = 4.4, decay = 2.35) {
    const sampleRate = ctx.sampleRate;
    const length = Math.max(1, Math.floor(sampleRate * durationSec));
    const preDelay = Math.floor(sampleRate * 0.024);
    const buffer = ctx.createBuffer(2, length, sampleRate);

    let seed = 918273;
    const nextRand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return (seed / 0xffffffff) * 2 - 1;
    };

    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let lp1 = 0;
      let lp2 = 0;
      for (let i = 0; i < length; i++) {
        if (i < preDelay) {
          data[i] = 0;
          continue;
        }
        const t = (i - preDelay) / Math.max(1, length - preDelay);
        const swell = Math.min(1, (i - preDelay) / (sampleRate * 0.08));
        const env = swell * Math.pow(1 - t, decay);
        const white = nextRand();
        // Two-pole dark-gold warmth smoothing
        lp1 = lp1 * 0.78 + white * 0.22;
        lp2 = lp2 * 0.68 + lp1 * 0.32;
        data[i] = lp2 * env;
      }
    }
    return buffer;
  }

  _rampMute(target, sec) {
    if (!this._ctx || !this._muteGain) return;
    const now = this._ctx.currentTime;
    const param = this._muteGain.gain;
    param.cancelScheduledValues(now);
    param.setValueAtTime(Math.max(0.0001, param.value), now);
    param.linearRampToValueAtTime(target, now + sec);
  }

  _ensureSchedulers() {
    if (!this._chordTimer) {
      this._scheduleNextChord();
    }
    if (!this._melodyTimer) {
      this._scheduleNextMelody(1200);
    }
  }

  _clearTimers() {
    if (this._chordTimer) {
      clearTimeout(this._chordTimer);
      this._chordTimer = null;
    }
    if (this._melodyTimer) {
      clearTimeout(this._melodyTimer);
      this._melodyTimer = null;
    }
  }

  _scheduleNextChord() {
    if (!this._running || this._muted) return;
    // Overlapping 13s chord cycle for seamless orchestral continuity
    this._chordTimer = setTimeout(() => {
      this._chordTimer = null;
      if (!this._running || this._muted) return;
      this._chordIndex = (this._chordIndex + 1) % CHORD_PROGRESSION.length;
      this._triggerChordBloom(CHORD_PROGRESSION[this._chordIndex], false);
      this._scheduleNextChord();
    }, 12500);
  }

  _scheduleNextMelody(delayMs) {
    if (!this._running || this._muted) return;
    const wait =
      typeof delayMs === 'number'
        ? delayMs
        : 2100 + ((this._noteStep * 733) % 1900); // organic 2.1s..4.0s breathing spacing

    this._melodyTimer = setTimeout(() => {
      this._melodyTimer = null;
      if (!this._running || this._muted) return;
      this._triggerFeltNote();
      this._scheduleNextMelody();
    }, wait);
  }

  /**
   * Spawns a lush, slowly blooming string/cello pad chord with subtle analog detune.
   */
  _triggerChordBloom(chord, immediate = false) {
    if (!this._ctx || this._ctx.state !== 'running' && this._ctx.state !== 'suspended') return;
    const ctx = this._ctx;
    const now = ctx.currentTime + 0.04;

    const attack = immediate ? 2.4 : 4.2;
    const sustain = 6.2;
    const release = 6.4;
    const totalDur = attack + sustain + release;

    // 1. Sub-octave warm cello pedal (sine + faint triangle)
    this._spawnPadVoice({
      freq: chord.bass,
      type: 'sine',
      detuneCents: 0,
      pan: 0,
      peakGain: 0.22,
      now,
      attack,
      sustain,
      release,
      totalDur,
    });
    this._spawnPadVoice({
      freq: chord.bass * 2,
      type: 'triangle',
      detuneCents: -3.5,
      pan: -0.18,
      peakGain: 0.075,
      now,
      attack,
      sustain,
      release,
      totalDur,
    });

    // 2. Detuned warm string ensemble layers across stereo field
    const pans = [-0.46, 0.42, -0.26, 0.30, 0.05];
    chord.pad.forEach((freq, idx) => {
      const pan = pans[idx % pans.length];
      const weight = idx < 2 ? 0.078 : 0.052;

      // Primary warm triangle voice
      this._spawnPadVoice({
        freq,
        type: 'triangle',
        detuneCents: -5.5 + idx * 1.4,
        pan,
        peakGain: weight,
        now,
        attack: attack + idx * 0.28,
        sustain,
        release,
        totalDur: totalDur + idx * 0.28,
      });

      // Soft detuned upper companion (subtle sawtooth heavily tamed by breathFilter)
      this._spawnPadVoice({
        freq,
        type: idx % 2 === 0 ? 'sawtooth' : 'sine',
        detuneCents: 5.8 - idx * 1.1,
        pan: -pan * 0.75,
        peakGain: idx % 2 === 0 ? weight * 0.34 : weight * 0.65,
        now,
        attack: attack + 0.35 + idx * 0.22,
        sustain,
        release,
        totalDur: totalDur + 0.35 + idx * 0.22,
      });
    });
  }

  _spawnPadVoice({ freq, type, detuneCents, pan, peakGain, now, attack, sustain, release, totalDur }) {
    const ctx = this._ctx;
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    osc.detune.setValueAtTime(detuneCents, now);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peakGain, now + attack);
    env.gain.setValueAtTime(peakGain, now + attack + sustain);
    env.gain.exponentialRampToValueAtTime(0.0001, now + totalDur);

    const panner = this._createPanner(ctx, pan);
    osc.connect(env);
    env.connect(panner);
    panner.connect(this._padBus);

    const handle = { osc, env, panner, stopped: false };
    this._activeVoices.add(handle);

    osc.onended = () => {
      handle.stopped = true;
      this._activeVoices.delete(handle);
      try {
        osc.disconnect();
        env.disconnect();
        panner.disconnect();
      } catch {
        // Already disconnected.
      }
    };

    osc.start(now);
    osc.stop(now + totalDur + 0.08);
  }

  /**
   * Plays a sparse, emotional felt-piano / celesta note (and occasional gentle fifth).
   */
  _triggerFeltNote() {
    if (!this._ctx || this._ctx.state === 'closed') return;
    const chord = CHORD_PROGRESSION[this._chordIndex];
    const scale = chord.melody;

    // Gentle deterministic-organic arpeggio sequence (never chaotic random jumps)
    const pattern = [0, 3, 5, 4, 2, 6, 3, 5, 1, 4, 7, 5];
    const stepIdx = pattern[this._noteStep % pattern.length];
    const noteFreq = scale[stepIdx % scale.length];
    const pan = Math.sin(this._noteStep * 0.95) * 0.44;
    const velocity = 0.115 + (this._noteStep % 3) * 0.018;

    this._playFeltPianoTone(noteFreq, pan, velocity, 4.2);

    // Every 4th note, add an ethereal hushed fifth or octave bloom 240ms later
    if (this._noteStep % 4 === 2) {
      const companion = noteFreq > 560 ? noteFreq * 0.5 : noteFreq * 1.4983; // soft fifth / lower octave
      setTimeout(() => {
        if (!this._running || this._muted) return;
        this._playFeltPianoTone(companion, -pan * 0.7, velocity * 0.52, 3.8);
      }, 260);
    }

    this._noteStep++;
  }

  _playFeltPianoTone(freq, pan, velocity, decaySec) {
    if (!this._ctx || !this._melodyBus || this._ctx.state === 'closed') return;
    const ctx = this._ctx;
    const now = ctx.currentTime + 0.02;

    // Warm acoustic string low-pass sweep (felt hammer dulls harmonics softly over decay)
    const toneFilter = ctx.createBiquadFilter();
    toneFilter.type = 'lowpass';
    toneFilter.frequency.setValueAtTime(Math.min(2600, freq * 3.4), now);
    toneFilter.frequency.exponentialRampToValueAtTime(Math.max(480, freq * 1.35), now + decaySec * 0.75);
    toneFilter.Q.value = 0.7;

    const panner = this._createPanner(ctx, pan);
    toneFilter.connect(panner);
    panner.connect(this._melodyBus);

    // Fundamental sine + warm triangle body + soft fast-decaying 2nd harmonic
    const partials = [
      { mult: 1.0, type: 'sine', amp: velocity, dur: decaySec },
      { mult: 1.0, type: 'triangle', amp: velocity * 0.22, dur: decaySec * 0.78 },
      { mult: 2.0, type: 'sine', amp: velocity * 0.14, dur: decaySec * 0.34 },
      { mult: 3.0, type: 'sine', amp: velocity * 0.035, dur: decaySec * 0.16 },
    ];

    partials.forEach((p) => {
      const osc = ctx.createOscillator();
      osc.type = p.type;
      osc.frequency.setValueAtTime(freq * p.mult, now);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(p.amp, now + 0.028); // soft felt hammer onset
      env.gain.exponentialRampToValueAtTime(0.0001, now + p.dur);

      osc.connect(env);
      env.connect(toneFilter);

      const handle = { osc, env, panner: null, stopped: false };
      this._activeVoices.add(handle);

      osc.onended = () => {
        handle.stopped = true;
        this._activeVoices.delete(handle);
        try {
          osc.disconnect();
          env.disconnect();
        } catch {
          // Ignore already-disconnected.
        }
      };

      osc.start(now);
      osc.stop(now + p.dur + 0.06);
    });
  }

  _releaseActiveVoices(fadeSec) {
    if (!this._ctx || this._ctx.state === 'closed') {
      this._activeVoices.clear();
      return;
    }
    const now = this._ctx.currentTime;
    for (const handle of this._activeVoices) {
      if (handle.stopped) continue;
      handle.stopped = true;
      try {
        handle.env.gain.cancelScheduledValues(now);
        handle.env.gain.setValueAtTime(Math.max(0.0001, handle.env.gain.value), now);
        handle.env.gain.linearRampToValueAtTime(0.0001, now + fadeSec);
        handle.osc.stop(now + fadeSec + 0.03);
      } catch {
        // Ignore already-stopped oscillator.
      }
    }
    this._activeVoices.clear();
  }
}

export default AmbientScore;

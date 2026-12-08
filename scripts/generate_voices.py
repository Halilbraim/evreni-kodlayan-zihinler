"""
Generate all 20 high-quality native-language neural TTS voice recordings for
"Evreni Kodlayan Zihinler" (V2) using Microsoft Edge Neural TTS (edge-tts).

Outputs 20 MP3 files into public/audio/<id>.mp3 covering 8+ languages:
Greek, Arabic, Italian, German (DE/AT/CH), French, British/Celtic/Indian/US English, Serbian.

Usage (inside temporary venv):
    python scripts/generate_voices.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import edge_tts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "public" / "audio"

VOICE_SPECS = [
    {
        "id": "pythagoras",
        "filename": "pythagoras.mp3",
        "locale": "el-GR",
        "gender": "Male",
        "preferred_voices": ["el-GR-NestorasNeural"],
        "rate": "-16%",
        "pitch": "-10Hz",
        "text": "Όλα είναι αριθμοί.",
    },
    {
        "id": "euclid",
        "filename": "euclid.mp3",
        "locale": "el-GR",
        "gender": "Male",
        "preferred_voices": ["el-GR-NestorasNeural"],
        "rate": "-12%",
        "pitch": "-6Hz",
        "text": "Δεν υπάρχει βασιλική οδός προς τη γεωμετρία.",
    },
    {
        "id": "archimedes",
        "filename": "archimedes.mp3",
        "locale": "el-GR",
        "gender": "Male",
        "preferred_voices": ["el-GR-NestorasNeural"],
        "rate": "-15%",
        "pitch": "-12Hz",
        "text": "Δώσε μου ένα σημείο στήριξης και θα κινήσω τη Γη.",
    },
    {
        "id": "khwarizmi",
        "filename": "khwarizmi.mp3",
        "locale": "ar-SA",
        "gender": "Male",
        "preferred_voices": ["ar-SA-HamedNeural", "ar-IQ-BasselNeural", "ar-EG-ShakirNeural"],
        "rate": "-10%",
        "pitch": "-8Hz",
        "text": "ما كان من حساب الجبر والمقابلة فهو أصل لكل قياس وعلم.",
    },
    {
        "id": "haytham",
        "filename": "haytham.mp3",
        "locale": "ar-EG",
        "gender": "Male",
        "preferred_voices": ["ar-EG-ShakirNeural", "ar-SY-LaithNeural", "ar-SA-HamedNeural"],
        "rate": "-12%",
        "pitch": "-5Hz",
        "text": "طالب الحق يشك فيما يقرأه، ويخضعه للبرهان والتجربة.",
    },
    {
        "id": "galileo",
        "filename": "galileo.mp3",
        "locale": "it-IT",
        "gender": "Male",
        "preferred_voices": ["it-IT-DiegoNeural", "it-IT-GiuseppeMultilingualNeural"],
        "rate": "-12%",
        "pitch": "-8Hz",
        "text": "La matematica è l'alfabeto nel quale Dio ha scritto l'universo.",
    },
    {
        "id": "kepler",
        "filename": "kepler.mp3",
        "locale": "de-AT",
        "gender": "Male",
        "preferred_voices": ["de-AT-JonasNeural", "de-DE-KillianNeural", "de-DE-ChristophNeural"],
        "rate": "-11%",
        "pitch": "-7Hz",
        "text": "Geometrie ist das Urbild der Schönheit der Welt.",
    },
    {
        "id": "pascal",
        "filename": "pascal.mp3",
        "locale": "fr-FR",
        "gender": "Male",
        "preferred_voices": [
            "fr-FR-HenriNeural",
            "fr-FR-RemyMultilingualNeural",
            "fr-CH-FabriceNeural",
            "fr-FR-YvesNeural",
        ],
        "rate": "-10%",
        "pitch": "-4Hz",
        "text": "L'homme n'est qu'un roseau, le plus faible de la nature ; mais c'est un roseau pensant.",
    },
    {
        "id": "newton",
        "filename": "newton.mp3",
        "locale": "en-GB",
        "gender": "Male",
        "preferred_voices": ["en-GB-RyanNeural", "en-GB-ThomasNeural"],
        "rate": "-13%",
        "pitch": "-9Hz",
        "text": "If I have seen further, it is by standing on the shoulders of giants.",
    },
    {
        "id": "euler",
        "filename": "euler.mp3",
        "locale": "de-CH",
        "gender": "Male",
        "preferred_voices": ["de-CH-JanNeural", "de-DE-ConradNeural", "de-DE-ChristophNeural"],
        "rate": "-10%",
        "pitch": "-5Hz",
        "text": "Nichts geschieht in der Welt, dem nicht irgendeine Maximum- oder Minimumregel zugrunde liegt.",
    },
    {
        "id": "laplace",
        "filename": "laplace.mp3",
        "locale": "fr-FR",
        "gender": "Male",
        "preferred_voices": ["fr-FR-YvesNeural", "fr-FR-HenriNeural"],
        "rate": "-10%",
        "pitch": "-7Hz",
        "text": "Ce que nous connaissons est peu de chose, ce que nous ignorons est immense.",
    },
    {
        "id": "gauss",
        "filename": "gauss.mp3",
        "locale": "de-DE",
        "gender": "Male",
        "preferred_voices": ["de-DE-ConradNeural", "de-DE-ChristophNeural"],
        "rate": "-10%",
        "pitch": "-7Hz",
        "text": "Die Mathematik ist die Königin der Wissenschaften.",
    },
    {
        "id": "faraday",
        "filename": "faraday.mp3",
        "locale": "en-GB",
        "gender": "Male",
        "preferred_voices": ["en-GB-ThomasNeural", "en-GB-RyanNeural"],
        "rate": "-10%",
        "pitch": "-4Hz",
        "text": "Nothing is too wonderful to be true, if it be consistent with the laws of nature.",
    },
    {
        "id": "maxwell",
        "filename": "maxwell.mp3",
        "locale": "en-IE",
        "gender": "Male",
        "preferred_voices": ["en-IE-ConnorNeural", "en-GB-RyanNeural"],
        "rate": "-9%",
        "pitch": "-3Hz",
        "text": "Thoroughly conscious ignorance is the prelude to every real advance in science.",
    },
    {
        "id": "tesla",
        "filename": "tesla.mp3",
        "locale": "sr-RS",
        "gender": "Male",
        "preferred_voices": ["sr-RS-NicholasNeural"],
        "rate": "-12%",
        "pitch": "-7Hz",
        "text": "Ако желиш да откријеш тајне универзума, размишљај у терминима енергије, фреквенције и вибрације.",
    },
    {
        "id": "curie",
        "filename": "curie.mp3",
        "locale": "fr-FR",
        "gender": "Female",
        "preferred_voices": ["fr-FR-DeniseNeural", "fr-FR-YvetteNeural", "fr-CH-ArianeNeural"],
        "rate": "-10%",
        "pitch": "-3Hz",
        "text": "Dans la vie, rien n'est à craindre, tout est à comprendre.",
    },
    {
        "id": "einstein",
        "filename": "einstein.mp3",
        "locale": "de-DE",
        "gender": "Male",
        "preferred_voices": ["de-DE-ChristophNeural", "de-DE-KillianNeural"],
        "rate": "-15%",
        "pitch": "-12Hz",
        "text": "Phantasie ist wichtiger als Wissen, denn Wissen ist begrenzt.",
    },
    {
        "id": "ramanujan",
        "filename": "ramanujan.mp3",
        "locale": "en-IN",
        "gender": "Male",
        "preferred_voices": ["en-IN-PrabhatNeural"],
        "rate": "-11%",
        "pitch": "-4Hz",
        "text": "An equation for me has no meaning, unless it expresses a thought of God.",
    },
    {
        "id": "turing",
        "filename": "turing.mp3",
        "locale": "en-GB",
        "gender": "Male",
        "preferred_voices": [
            "en-GB-OliverNeural",
            "en-GB-AlfieNeural",
            "en-GB-ThomasNeural",
            "en-GB-RyanNeural",
        ],
        "rate": "-4%",
        "pitch": "+2Hz",
        "text": "We can only see a short distance ahead, but we can see plenty there that needs to be done.",
    },
    {
        "id": "feynman",
        "filename": "feynman.mp3",
        "locale": "en-US",
        "gender": "Male",
        "preferred_voices": ["en-US-AndrewNeural", "en-US-GuyNeural"],
        "rate": "-3%",
        "pitch": "-2Hz",
        "text": "I would rather have questions that can't be answered than answers that can't be questioned.",
    },
]

# MPEG Audio Layer III frame parsing tables for pure-Python MP3 verification.
MPEG1_BITRATES = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
MPEG2_BITRATES = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]

SAMPLE_RATES = {
    3: [44100, 48000, 32000],  # MPEG 1
    2: [22050, 24000, 16000],  # MPEG 2
    0: [11025, 12000, 8000],   # MPEG 2.5
}


def inspect_mp3(path: Path) -> Dict[str, object]:
    """Validate MP3 binary structure and extract bitrate, sample rate, and duration."""
    data = path.read_bytes()
    size = len(data)
    offset = 0

    if size >= 10 and data[:3] == b"ID3":
        tag_size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        offset = 10 + tag_size

    frames = 0
    total_duration = 0.0
    detected_sr: Optional[int] = None
    detected_br: Optional[int] = None
    mpeg_label = "unknown"

    while offset + 4 <= size:
        b0, b1, b2 = data[offset], data[offset + 1], data[offset + 2]
        if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
            offset += 1
            continue

        version_id = (b1 >> 3) & 0x03
        layer = (b1 >> 1) & 0x03
        bitrate_idx = (b2 >> 4) & 0x0F
        sr_idx = (b2 >> 2) & 0x03
        padding = (b2 >> 1) & 0x01

        if version_id == 1 or layer != 1 or bitrate_idx in (0, 15) or sr_idx == 3:
            offset += 1
            continue

        sample_rate = SAMPLE_RATES[version_id][sr_idx]
        if version_id == 3:
            bitrate_kbps = MPEG1_BITRATES[bitrate_idx]
            samples_per_frame = 1152
            frame_len = int((144 * bitrate_kbps * 1000) / sample_rate) + padding
            mpeg_label = "MPEG-1 Layer III"
        else:
            bitrate_kbps = MPEG2_BITRATES[bitrate_idx]
            samples_per_frame = 576
            frame_len = int((72 * bitrate_kbps * 1000) / sample_rate) + padding
            mpeg_label = "MPEG-2 Layer III" if version_id == 2 else "MPEG-2.5 Layer III"

        if frame_len < 4 or offset + frame_len > size:
            break

        if detected_sr is None:
            detected_sr = sample_rate
            detected_br = bitrate_kbps

        frames += 1
        total_duration += samples_per_frame / sample_rate
        offset += frame_len

    return {
        "size_bytes": size,
        "frames": frames,
        "duration_sec": round(total_duration, 2),
        "sample_rate_hz": detected_sr,
        "bitrate_kbps": detected_br,
        "format": mpeg_label,
        "valid": size > 8_192 and frames >= 15 and total_duration >= 1.1,
    }


def select_voice(
    spec: Dict[str, object],
    available_voices: List[Dict[str, object]],
) -> str:
    """Pick the highest-priority available native neural voice matching gender & locale."""
    available_by_name = {v["ShortName"]: v for v in available_voices}
    for candidate in spec["preferred_voices"]:
        if candidate in available_by_name:
            return candidate

    locale = str(spec["locale"])
    gender = str(spec.get("gender", "Male"))
    for voice in available_voices:
        if voice.get("Locale") == locale and voice.get("Gender") == gender:
            return str(voice["ShortName"])

    lang_prefix = locale.split("-")[0] + "-"
    for voice in available_voices:
        if str(voice.get("Locale", "")).startswith(lang_prefix) and voice.get("Gender") == gender:
            return str(voice["ShortName"])

    raise RuntimeError(f"No suitable {gender} voice found for {spec['id']} ({locale})")


async def generate_one(
    spec: Dict[str, object],
    voice_name: str,
) -> Tuple[str, str, Path, Dict[str, object]]:
    out_path = OUTPUT_DIR / str(spec["filename"])
    communicate = edge_tts.Communicate(
        text=str(spec["text"]),
        voice=voice_name,
        rate=str(spec["rate"]),
        pitch=str(spec["pitch"]),
    )
    await communicate.save(str(out_path))
    meta = inspect_mp3(out_path)
    return str(spec["id"]), voice_name, out_path, meta


async def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching available Edge Neural TTS voices...")
    available_voices = None
    for attempt in range(1, 5):
        try:
            available_voices = await edge_tts.list_voices()
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  list_voices attempt {attempt} failed: {exc}")
            await asyncio.sleep(1.5 * attempt)

    if not available_voices:
        print("ERROR: Could not fetch Edge Neural TTS voice list.", file=sys.stderr)
        return 1

    print(f"Found {len(available_voices)} neural voices.")

    all_ok = True
    for idx, spec in enumerate(VOICE_SPECS, start=1):
        voice_name = select_voice(spec, available_voices)
        print(
            f"[{idx:02d}/20] {spec['filename']} "
            f"[voice={voice_name}, rate={spec['rate']}, pitch={spec['pitch']}]..."
        )
        last_err: Optional[Exception] = None
        for attempt in range(1, 5):
            try:
                _, used_voice, out_path, meta = await generate_one(spec, voice_name)
                status = "OK" if meta["valid"] else "INVALID"
                print(
                    f"  -> {status} | {out_path.name} | {meta['size_bytes']:,} bytes "
                    f"| {meta['duration_sec']}s | {meta['format']} "
                    f"| {meta['sample_rate_hz']} Hz | {meta['bitrate_kbps']} kbps "
                    f"| {meta['frames']} frames | voice={used_voice}"
                )
                if not meta["valid"]:
                    all_ok = False
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"  Attempt {attempt} failed for {spec['id']}: {exc}")
                await asyncio.sleep(1.5 * attempt)

        if last_err is not None:
            print(f"  FAILED permanently for {spec['id']}: {last_err}")
            all_ok = False

        # Gentle pacing to avoid transient Bing TTS 503 throttling.
        await asyncio.sleep(0.35)

    if not all_ok:
        print("\nERROR: One or more MP3 files failed generation or verification.", file=sys.stderr)
        return 1

    print("\nAll 20 MP3 voice recordings generated and verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

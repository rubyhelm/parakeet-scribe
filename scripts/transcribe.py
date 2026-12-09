"""Transcribe an English meeting recording with speaker labels.

Pipeline:
  1. ffmpeg -> temporary 16 kHz mono PCM WAV (deleted afterwards)
  2. nvidia/parakeet-tdt-0.6b-v2              -> words with start/end times
  3. nvidia/diar_streaming_sortformer_4spk-v2.1 -> speaker segments (start, end, speaker)
  4. each word -> speaker with maximum temporal overlap; consecutive words -> turns
  5. write <stem>.transcript.json and <stem>.transcript.md

Usage:
  uv run --project <skill_dir> python <skill_dir>/scripts/transcribe.py <file> [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

ASR_MODEL = "nvidia/parakeet-tdt-0.6b-v2"
DIAR_MODEL = "nvidia/diar_streaming_sortformer_4spk-v2.1"
SUPPORTED_EXTS = {".mp4", ".m4a", ".wav", ".mp3", ".mkv"}
SAMPLE_RATE = 16_000

# Parakeet uses full attention by default; above this duration switch to local
# attention so long meetings fit in consumer-GPU memory (model card recipe).
LONG_AUDIO_SECONDS = 8 * 60

# Sortformer streaming settings for offline use: the model card's
# "very high latency" configuration (units are 80 ms frames).
SORTFORMER_STREAMING = {
    "chunk_len": 340,
    "chunk_right_context": 40,
    "fifo_len": 40,
    "spkcache_update_period": 300,
    "spkcache_len": 188,
}


class ScribeError(Exception):
    """An error with a message meant for the user; printed without a traceback."""


def log(msg: str) -> None:
    print(f"[parakeet-scribe] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class Word:
    word: str
    start: float
    end: float
    speaker: str | None = None


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


@dataclass
class Turn:
    speaker: str
    start: float
    end: float
    text: str = ""
    words: list[Word] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #
def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise ScribeError(
            "ffmpeg was not found on PATH. Install it (e.g. `winget install Gyan.FFmpeg`, "
            "`brew install ffmpeg` or `apt install ffmpeg`) and open a new terminal."
        )
    return path


def require_device(allow_cpu: bool) -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if not torch.backends.cuda.is_built():
        reason = (
            f"the installed PyTorch ({torch.__version__}) is a CPU-only build. "
            "Reinstall the environment with `uv sync` so torch comes from the CUDA index."
        )
    else:
        reason = (
            "PyTorch has CUDA support but no GPU is visible. Check `nvidia-smi`, "
            "the NVIDIA driver, and CUDA_VISIBLE_DEVICES."
        )
    if allow_cpu:
        log(f"WARNING: CUDA unavailable ({reason}) Running on CPU; this will be very slow.")
        return "cpu"
    raise ScribeError(f"CUDA is not available: {reason} (Pass --cpu to run slowly on CPU anyway.)")


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #
def convert_to_wav(ffmpeg: str, src: Path, dst: Path) -> float:
    """Decode any audio/video input to 16 kHz mono 16-bit PCM WAV. Returns duration in seconds."""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not dst.exists():
        detail = (proc.stderr or "").strip().splitlines()
        tail = detail[-1] if detail else f"exit code {proc.returncode}"
        raise ScribeError(f"ffmpeg could not decode {src.name}: {tail}")
    with wave.open(str(dst), "rb") as w:
        duration = w.getnframes() / float(w.getframerate())
    if duration <= 0.0:
        raise ScribeError(f"{src.name} contains no audio.")
    return duration


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def quiet_nemo(verbose: bool) -> None:
    """Silence library chatter so stderr shows only this script's progress.

    Must run before torch/NeMo are imported: several of these loggers warn at
    import time, and tqdm reads TQDM_DISABLE only once.
    """
    import logging

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if verbose:
        return
    # Sortformer's "Streaming Steps" bar cannot be disabled through its API.
    os.environ.setdefault("TQDM_DISABLE", "1")
    for name in ("nv_one_logger", "torch.utils.flop_counter", "lightning", "pytorch_lightning"):
        logging.getLogger(name).setLevel(logging.ERROR)

    from nemo.utils import logging as nemo_logging

    nemo_logging.setLevel(logging.ERROR)
    # transcribe()/diarize() reset NeMo's level to WARNING internally, so a level
    # alone is not enough; a logger filter survives those resets.
    logging.getLogger("nemo_logger").addFilter(lambda record: record.levelno >= logging.ERROR)


def free_model(model, device: str) -> None:
    del model
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def transcribe_words(wav: Path, duration: float, device: str) -> list[Word]:
    import torch
    from nemo.collections.asr.models import ASRModel

    log(f"Loading {ASR_MODEL} (downloaded on first use; may take minutes) ...")
    model = ASRModel.from_pretrained(model_name=ASR_MODEL, map_location=device)
    model.eval()

    def use_local_attention() -> None:
        model.change_attention_model("rel_pos_local_attn", [256, 256])
        model.change_subsampling_conv_chunking_factor(1)

    if duration > LONG_AUDIO_SECONDS:
        log(f"Audio is {fmt_ts(duration)} long; using local attention.")
        use_local_attention()

    def run():
        with torch.inference_mode():
            return model.transcribe([str(wav)], batch_size=1, timestamps=True, verbose=False)

    log("Transcribing ...")
    try:
        output = run()
    except torch.OutOfMemoryError:
        if duration > LONG_AUDIO_SECONDS:
            raise ScribeError(
                "The GPU ran out of memory during transcription. Close other GPU programs and retry."
            )
        log("Out of GPU memory with full attention; retrying with local attention ...")
        torch.cuda.empty_cache()
        use_local_attention()
        output = run()

    hyp = output[0]
    raw_words = (getattr(hyp, "timestamp", None) or {}).get("word") or []
    words = [
        Word(word=w["word"], start=round(float(w["start"]), 3), end=round(float(w["end"]), 3))
        for w in raw_words
        if str(w.get("word", "")).strip()
    ]
    free_model(model, device)
    return words


def diarize_segments(wav: Path, device: str, verbose: bool = False) -> list[Segment]:
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel

    if not verbose:
        # The "Streaming Steps" bar passes disable= explicitly, overriding TQDM_DISABLE.
        import nemo.collections.asr.models.sortformer_diar_models as sortformer_mod

        _tqdm = sortformer_mod.tqdm
        sortformer_mod.tqdm = lambda *a, **k: _tqdm(*a, **{**k, "disable": True})

    log(f"Loading {DIAR_MODEL} (downloaded on first use) ...")
    model = SortformerEncLabelModel.from_pretrained(model_name=DIAR_MODEL, map_location=device)
    model.eval()
    modules = model.sortformer_modules
    for key, value in SORTFORMER_STREAMING.items():
        setattr(modules, key, value)
    if hasattr(modules, "_check_streaming_parameters"):
        modules._check_streaming_parameters()

    log("Diarizing ...")
    try:
        with torch.inference_mode():
            result = model.diarize(audio=[str(wav)], batch_size=1, verbose=False)
    except torch.OutOfMemoryError:
        raise ScribeError(
            "The GPU ran out of memory during diarization. Close other GPU programs and retry."
        )
    free_model(model, device)

    # diarize() may return (segments, tensors); segments is one list per file,
    # each entry "start end speaker_N" (or an equivalent sequence).
    if isinstance(result, tuple):
        result = result[0]
    segments = [parse_segment(item) for item in result[0]]
    return sorted(segments, key=lambda s: (s.start, s.end))


def parse_segment(item) -> Segment:
    parts = item.split() if isinstance(item, str) else list(item)
    if len(parts) < 3:
        raise ScribeError(f"Unexpected diarization output: {item!r}")
    start, end, label = float(parts[0]), float(parts[1]), str(parts[2])
    return Segment(start=round(start, 3), end=round(end, 3), speaker=normalize_speaker(label))


def normalize_speaker(label: str) -> str:
    """'speaker_0' -> 'SPEAKER_00'."""
    digits = "".join(ch for ch in label if ch.isdigit())
    return f"SPEAKER_{int(digits):02d}" if digits else label.upper()


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def assign_speakers(words: list[Word], segments: list[Segment]) -> None:
    """Give each word the speaker whose segments overlap it the most.

    Words that overlap no segment (diarizer heard silence) take the speaker of the
    nearest segment; with no segments at all they take the previous word's speaker.
    """
    previous: str | None = None
    for w in words:
        overlap: dict[str, float] = {}
        for s in segments:
            if s.start >= w.end:
                break  # segments are sorted by start
            o = min(w.end, s.end) - max(w.start, s.start)
            if o > 0:
                overlap[s.speaker] = overlap.get(s.speaker, 0.0) + o

        if overlap:
            speaker = max(overlap, key=overlap.get)
        elif segments:
            mid = (w.start + w.end) / 2
            nearest = min(segments, key=lambda s: max(s.start - mid, mid - s.end, 0.0))
            speaker = nearest.speaker
        else:
            speaker = previous or "SPEAKER_00"

        w.speaker = speaker
        previous = speaker


def build_turns(words: list[Word]) -> list[Turn]:
    turns: list[Turn] = []
    for w in words:
        if turns and turns[-1].speaker == w.speaker:
            turns[-1].words.append(w)
            turns[-1].end = w.end
        else:
            turns.append(Turn(speaker=w.speaker or "SPEAKER_00", start=w.start, end=w.end, words=[w]))
    for t in turns:
        t.text = " ".join(w.word for w in t.words)
    return turns


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def write_outputs(
    src: Path, out_dir: Path, duration: float, turns: list[Turn], segments: list[Segment]
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{src.stem}.transcript.json"
    md_path = out_dir / f"{src.stem}.transcript.md"
    speakers = sorted({t.speaker for t in turns})

    doc = {
        "source": str(src),
        "duration_seconds": round(duration, 3),
        "models": {"asr": ASR_MODEL, "diarization": DIAR_MODEL},
        "speakers": speakers,
        "turns": [
            {
                "speaker": t.speaker,
                "start": t.start,
                "end": t.end,
                "text": t.text,
                "words": [{"word": w.word, "start": w.start, "end": w.end} for w in t.words],
            }
            for t in turns
        ],
        "diarization_segments": [asdict(s) for s in segments],
    }
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Transcript: {src.name}",
        "",
        f"- Duration: {fmt_ts(duration)}",
        f"- Speakers: {', '.join(speakers) if speakers else 'none detected'}",
        f"- Models: {ASR_MODEL}, {DIAR_MODEL}",
        "",
    ]
    for t in turns:
        lines.append(f"[{fmt_ts(t.start)}] {t.speaker}: {t.text}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Transcribe an English recording with speaker diarization (Parakeet + Sortformer)."
    )
    p.add_argument("input", type=Path, help="Audio/video file: " + ", ".join(sorted(SUPPORTED_EXTS)))
    p.add_argument(
        "--output-dir", type=Path, default=None,
        help="Where to write <name>.transcript.json/.md (default: next to the input).",
    )
    p.add_argument("--cpu", action="store_true", help="Allow running on CPU if CUDA is unavailable (slow).")
    p.add_argument("--verbose", action="store_true", help="Show NeMo/library logs and progress bars.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src: Path = args.input.expanduser().resolve()
    if not src.is_file():
        raise ScribeError(f"Input file not found: {src}")
    if src.suffix.lower() not in SUPPORTED_EXTS:
        raise ScribeError(
            f"Unsupported file type '{src.suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTS))}"
        )
    out_dir = (args.output_dir.expanduser().resolve() if args.output_dir else src.parent)

    ffmpeg = require_ffmpeg()
    quiet_nemo(args.verbose)  # before torch is imported: tqdm reads TQDM_DISABLE on first import
    device = require_device(args.cpu)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="parakeet-scribe-", ignore_cleanup_errors=True) as tmp:
        wav = Path(tmp) / "audio_16k_mono.wav"
        log(f"Converting {src.name} to 16 kHz mono WAV ...")
        duration = convert_to_wav(ffmpeg, src, wav)
        log(f"Audio duration: {fmt_ts(duration)}")

        words = transcribe_words(wav, duration, device)
        if not words:
            raise ScribeError("No speech was recognized in the recording.")
        segments = diarize_segments(wav, device, args.verbose)

    assign_speakers(words, segments)
    turns = build_turns(words)
    json_path, md_path = write_outputs(src, out_dir, duration, turns, segments)

    log(
        f"Done in {time.perf_counter() - t0:.1f}s: {len(words)} words, "
        f"{len(turns)} turns, {len({t.speaker for t in turns})} speaker(s)."
    )
    print(json_path)
    print(md_path)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ScribeError as e:
        log(f"ERROR: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        log("Interrupted.")
        sys.exit(130)

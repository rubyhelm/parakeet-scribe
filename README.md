# parakeet-scribe

A [Claude Code skill](https://docs.claude.com/en/docs/claude-code/skills) that turns
English meeting recordings into speaker-labeled transcripts and meeting notes. It
runs fully locally on an NVIDIA GPU; no audio leaves your machine.

It uses two NVIDIA NeMo models:

| Step | Model | What it does |
|---|---|---|
| Speech-to-text | [`nvidia/parakeet-tdt-0.6b-v2`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | English transcription with punctuation and word-level timestamps |
| Diarization | [`nvidia/diar_streaming_sortformer_4spk-v2.1`](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | Who spoke when, **up to 4 speakers** |

Each word is assigned to the speaker whose segment overlaps it most. Consecutive
words from the same speaker are then grouped into turns:

```
[00:00:00] SPEAKER_00: Hello, team, the release is ready for testing.
[00:00:04] SPEAKER_01: Great, I will start the checks this afternoon.
```

## Requirements

| | Requirement | Notes |
|---|---|---|
| GPU | NVIDIA GPU with CUDA support | Tested on an RTX 3060 with 12 GB VRAM. The two models are loaded one at a time. Recordings longer than 8 minutes switch Parakeet to local attention to save memory. GPUs with less than 12 GB are untested. |
| Driver | NVIDIA driver with CUDA 13.0 support (R580 or newer) | PyTorch comes from the `cu130` wheel index. No CUDA toolkit or `nvcc` is needed. Check your driver with `nvidia-smi`. |
| ffmpeg | `ffmpeg` on `PATH` | Decodes the input to 16 kHz mono WAV. Windows: `winget install Gyan.FFmpeg`. macOS: `brew install ffmpeg`. Linux: `apt install ffmpeg`. |
| uv | [uv](https://docs.astral.sh/uv/) 0.5 or newer | Creates the isolated environment. uv downloads Python 3.12 itself if you don't have a suitable one. |
| Python | 3.12.1 to 3.12.x (managed by uv) | 3.12.0 is excluded because of a bug that prints a traceback at exit. |
| Disk | about 4 GB for `.venv`, about 3 GB for models | Models go to the Hugging Face cache (`~/.cache/huggingface`, or `HF_HOME` if set) on first run. |
| OS | Windows 11 (tested); Linux should work | macOS is not supported (no CUDA). |

There is a CPU fallback (`--cpu`), but it is very slow and intended for emergencies only.

## Installation

### 1. Get the code

```bash
git clone <this-repo-url> parakeet-scribe
cd parakeet-scribe
```

### 2. Create the environment

```bash
uv sync
```

This installs NeMo 3.x and CUDA-enabled PyTorch into `./.venv` (a few GB). On a
slow connection, raise uv's download timeout:

```bash
UV_HTTP_TIMEOUT=300 uv sync               # bash
$env:UV_HTTP_TIMEOUT=300; uv sync         # PowerShell
```

### 3. Check the GPU is visible

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This should print `True` and your GPU name.

### 4. Optional: first run

The first transcription downloads about 3 GB of models. To get that out of the
way, run the script once on any short recording:

```bash
uv run python scripts/transcribe.py "path/to/short-clip.m4a"
```

## Install as a Claude Code skill

Claude Code discovers personal skills in `~/.claude/skills/<skill-name>/`. It
can also use project skills in `<project>/.claude/skills/<skill-name>/`. The
folder must be named `parakeet-scribe` and contain `SKILL.md` at its top level.

A link is better than a copy. You keep a single checkout, and `git pull` updates
the skill in place.

**macOS / Linux**

```bash
mkdir -p ~/.claude/skills
ln -s "$(pwd)" ~/.claude/skills/parakeet-scribe
```

**Windows (PowerShell)**: a directory junction needs no admin rights or Developer Mode:

```powershell
New-Item -ItemType Directory -Force "$HOME\.claude\skills" | Out-Null
New-Item -ItemType Junction -Path "$HOME\.claude\skills\parakeet-scribe" -Target (Get-Location).Path
```

**Copying instead.** A Python virtual environment cannot be moved, so copy the
folder *without* `.venv`, then rebuild the environment in the new location:

```bash
mkdir -p ~/.claude/skills/parakeet-scribe
rsync -a --exclude .venv ./ ~/.claude/skills/parakeet-scribe/
cd ~/.claude/skills/parakeet-scribe && uv sync
```

On Windows, use `robocopy . "$HOME\.claude\skills\parakeet-scribe" /E /XD .venv .git`,
then run `uv sync` in that folder.

Restart Claude Code (or start a new session). The skill should then show up
when you ask Claude which skills are available.

## Example prompts

Claude picks the skill up from requests like these:

- "Transcribe `D:\Recordings\standup-2026-12-08.m4a` and tell me who said what."
- "Here's our design review recording: `~/Videos/design-review.mp4`. Give me a
  speaker-labeled transcript."
- "Turn `weekly-sync.mkv` into meeting notes with decisions and action items."
- "Transcribe `interview.wav`. SPEAKER_00 is me (Sam) and SPEAKER_01 is the
  candidate, Priya."
- "Did anyone agree to a deadline in `planning-call.mp3`? Cite the timestamp."
- "Transcribe the recordings in `./meetings/` and put the transcripts in `./transcripts/`."

After transcribing, Claude reports the speaker count and shows a sample turn from
each speaker. It then offers to:

1. **Map labels to names** (`SPEAKER_00 → Dana`). The raw transcript is left
   untouched; names are applied in the notes.
2. **Write meeting notes** to `<name>.notes.md` with sections for Attendees, Key
   Decisions, Action Items (each citing its timestamp) and the Full Timestamped
   Transcript.

If you mention a meeting with 5 or more participants, Claude warns you first:
Sortformer v2.1 cannot separate more than 4 voices, so speaker labels for extra
people get merged. The words themselves are still transcribed correctly.

## Running the script directly

You can also run it without Claude:

```bash
uv run --project /path/to/parakeet-scribe python /path/to/parakeet-scribe/scripts/transcribe.py "<recording>" [--output-dir DIR] [--verbose] [--cpu]
```

| Option | Effect |
|---|---|
| `<recording>` | `.mp4`, `.m4a`, `.wav`, `.mp3` or `.mkv`. Convert other formats with ffmpeg first. |
| `--output-dir DIR` | Where to write the outputs (default: next to the recording) |
| `--verbose` | Show NeMo and library logs and progress bars |
| `--cpu` | Allow CPU if CUDA is unavailable (very slow) |

Outputs are `<name>.transcript.md` (readable) and `<name>.transcript.json`. The
JSON holds the speakers, turns with per-word timings, and the raw diarization
segments. On success, stdout contains just the two output paths; progress goes
to stderr.

On the test machine, a 10–30 second clip takes about 30–40 s end to end. Most of
that is loading the two models.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ffmpeg was not found on PATH` | Install ffmpeg, then open a new terminal. |
| `CUDA is not available: ... CPU-only build` | Run `uv sync` again so torch comes from the CUDA index. |
| `CUDA is not available: ... no GPU is visible` | Check `nvidia-smi`, the driver version, and `CUDA_VISIBLE_DEVICES`. |
| `The GPU ran out of memory` | Close other GPU-heavy programs (games, other models) and retry. |
| `UnpicklingError: Weights only load failed` while loading Sortformer | Seen once right after rebuilding the environment, and not reproducible. Retry. If it persists, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. |
| uv warns about `python3.14.exe` or another broken interpreter | Harmless. uv is reporting an unrelated broken Python on your `PATH`. |
| Speakers merged or mislabeled | Is the meeting over 4 speakers, or is there heavy cross-talk? Both are model limits. |

## Repository layout

```
parakeet-scribe/
├── SKILL.md              # instructions Claude follows (frontmatter + workflow)
├── README.md             # this file
├── pyproject.toml        # uv project: NeMo + CUDA PyTorch, Python 3.12
├── uv.lock               # locked dependency versions
├── .python-version
└── scripts/
    └── transcribe.py     # ffmpeg → Parakeet → Sortformer → alignment → JSON/Markdown
```

## Licences

The models are downloaded from Hugging Face under their own terms:

- `nvidia/parakeet-tdt-0.6b-v2`: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- `nvidia/diar_streaming_sortformer_4spk-v2.1`: [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)

Check that your use is allowed under both licences.

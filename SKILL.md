---
name: parakeet-scribe
description: Transcribes English meeting recordings locally on an NVIDIA GPU with speaker diarization (who spoke when), using NVIDIA Parakeet TDT 0.6B v2 for speech-to-text and Streaming Sortformer v2.1 for up to 4 speakers. Use when the user wants to transcribe a meeting, call, interview or other audio/video recording (.mp4, .m4a, .wav, .mp3, .mkv), get a speaker-labeled transcript, identify who said what, or turn a recording into meeting notes, minutes, decisions or action items.
---

# Parakeet Scribe

Local, offline transcription with speaker labels. Output is a timestamped
transcript where each turn is attributed to `SPEAKER_00`, `SPEAKER_01`, ...

## Before running

- **Speaker limit: at most 4 speakers.** Sortformer v2.1 cannot separate more
  than 4 voices; extra people get merged into one of the 4 labels. If the user
  says (or the context suggests) the meeting had **5 or more participants**,
  warn them before running that speaker labels will be unreliable, and proceed
  only if they still want it. The words themselves are unaffected.
- English only. Overlapping speech is attributed to the dominant speaker.
- If `<name>.transcript.md` already exists next to the recording (or in the
  requested output directory), reuse it instead of re-transcribing, unless the
  user asks for a fresh run.

## Run the script

Always run the bundled script with Bash. Do not write inline Python, and do not
import NeMo yourself.

```bash
uv run --project "${CLAUDE_SKILL_DIR}" python "${CLAUDE_SKILL_DIR}/scripts/transcribe.py" "<recording>" [--output-dir "<dir>"]
```

- Use these absolute paths exactly; the working directory is the user's
  project, not this skill folder. Quote every path (Windows paths often contain
  spaces).
- Default output location: next to the recording.
- Set the Bash timeout to the maximum (600000 ms). For recordings longer than
  about 30 minutes, run it in the background and wait for completion.
- The first run downloads both models (about 3 GB), which can take several
  minutes; tell the user if it is slow.
- Other formats (.webm, .flac, .ogg, ...) are rejected: convert them first, e.g.
  `ffmpeg -i "<in>" -ac 1 -ar 16000 "<scratch>/<name>.wav"`, then run on the WAV.

**Output.** On success the script exits 0 and prints exactly two lines on stdout:
the paths of `<name>.transcript.json` and `<name>.transcript.md`. Progress
lines go to stderr, prefixed `[parakeet-scribe]`. The Markdown looks like:

```
[00:00:00] SPEAKER_00: Hello, team, the release is ready for testing.
[00:00:04] SPEAKER_01: Great, I will start the checks this afternoon.
```

The JSON has `speakers`, `turns` (speaker, start, end, text, per-word timings)
and the raw `diarization_segments`. Read it only when you need word timings.

## When it fails

Errors are printed as `[parakeet-scribe] ERROR: ...` with exit code 1. Report
the fix to the user rather than retrying blindly.

| Error | What to do |
|---|---|
| `ffmpeg was not found` | User must install ffmpeg and reopen the terminal. |
| `CUDA is not available` | Relay the reason given. `--cpu` exists but is very slow; use it only if the user agrees. |
| `ran out of memory` | Ask the user to close other GPU programs, then retry once. |
| `Unsupported file type` | Convert with ffmpeg as shown above. |
| `UnpicklingError: Weights only load failed` | Seen once, transiently; retry once. If it persists, rerun with env `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. |
| `uv` not found / env errors | Run `uv sync` in `${CLAUDE_SKILL_DIR}` (needs network). |

For a full library log when debugging, add `--verbose`.

## After transcription

1. **Report and check the speaker count.** Tell the user the duration, number
   of speakers found and turn count. If exactly 4 speakers were found, remind
   them that larger meetings get merged at this limit.
2. **Offer speaker names.** Show the first one or two turns of each speaker
   (with timestamps) so the user can recognize voices, then ask whether they
   want to map labels to real names, e.g. `SPEAKER_00 → Dana`. Suggest names
   only when the transcript itself makes them clear (someone is greeted or
   introduces themselves), and say they are guesses. Never edit the raw
   `.transcript.md` / `.json`; names go into the notes file below.
3. **Offer meeting notes.** Ask whether they want a summary in this template,
   saved as `<name>.notes.md` next to the transcript:

```markdown
# <Meeting title or recording name> (<date if known>)

## Attendees
- <Name or SPEAKER_xx>: <role, if stated in the meeting>

## Key Decisions
- <Decision> [HH:MM:SS]

## Action Items
- [ ] <Owner>: <task> (due <date, if stated>) [HH:MM:SS]

## Full Timestamped Transcript
[HH:MM:SS] <Name>: <text>
```

Rules for the notes:
- Use only what was said in the transcript. Cite the timestamp of the turn that
  supports each decision and action item. Write "None recorded" for an empty
  section instead of inventing content.
- Don't retype the Full Timestamped Transcript section. Generate it from the
  raw file with Bash, applying the name mapping and skipping the header lines
  (transcript lines start with `[`):
  ```bash
  grep '^\[' "<name>.transcript.md" | sed -e 's/\] SPEAKER_00:/] Dana:/' -e 's/\] SPEAKER_01:/] Lee:/' >> "<name>.notes.md"
  ```
- For long transcripts, read the Markdown in parts (or grep for topics) rather
  than loading it all at once.

Follow-up questions about the meeting should use the existing transcript, not a
new run.

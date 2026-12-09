# Batch transcription with speaker labels

Drop audio files into `todo/`, run one command, and get a timestamped transcript for each file with the speakers named Speaker 1, Speaker 2, and so on. Each finished audio file moves to `finished/` next to its transcript. The tool runs on the CPU only.

Speech to text: faster-whisper. Speaker labels: pyannote (`pyannote/speaker-diarization-community-1`).

## Run

```bash
cd batch-transcribe && uv run transcribe.py
```

The script lists its own Python dependencies, so `uv run` sets those up. It also needs `ffmpeg` and `ffprobe` on the PATH; without them every file fails with `ffmpeg not found`. The first run downloads the models (about 1.5 GB for `medium`) and installs the packages; allow time and a network connection. Recordings that carry no stored length (some live recordings) are accepted; the progress line then shows `?` for the total. At the start of a run, temporary folders of this tool that are more than two days old in the system temp folder (left by a killed run) are removed.

Flags (all optional):

| Flag | Meaning |
| :-- | :-- |
| `--model NAME` | faster-whisper model. Default `medium`. |
| `--language CODE` | Language code. Default `en`. `auto` detects it. |
| `--speakers N` | The exact number of speakers. Leave it out to let pyannote estimate. |

Supported files: `.mp3 .wav .m4a .flac .ogg .opus .aac .wma .mp4 .mkv`, at the top level of `todo/` only.

## Command-line use

The tool installs as the command `batch-transcribe`, so any agent or pipeline can call it from any directory:

```bash
uv tool install -e ./batch-transcribe
batch-transcribe --version   # batch-transcribe 2.0
```

**Home folder.** The default `todo/`, `finished/` and `logs/` sit inside the home folder, chosen as: the `BATCH_TRANSCRIBE_HOME` environment variable if set; otherwise the folder holding `transcribe.py` when that folder holds a `pyproject.toml` (a source checkout or an editable install, so `uv run transcribe.py` behaves as always); otherwise `~/.local/share/batch-transcribe`. Missing folders are created on first use. Explicit `--input` and `--output` do not need `todo/` or `finished/`, but the run log still goes to `<home>/logs/`.

**Flags.** All optional; with none given the tool runs queue mode (`todo/` to `finished/`) exactly as above.

| Flag | Meaning |
| :-- | :-- |
| `--input PATH` | A file or a folder. With a path given, the audio is never moved (explicit mode). A folder is read at its top level only. |
| `--output DIR` | Where results go. Created if missing. The lock, the name-refusal rule and recovery apply per output folder; runs with different output folders may overlap. |
| `--name STEM` | The result's file stem (`<stem>.md`, `<stem>.json`); the `Source:` line keeps the audio name. Only with a single input file. |
| `--fast` | Quick preset: model `base.en` unless `--model` is given, and no speaker step. The `.md` blocks then carry no speaker label and the data file has `speaker: null` on every segment. |
| `--hotwords FILE` | A list of favoured words, one entry per line, blank lines and `#` comments ignored, joined with single spaces. A missing file is a bad argument (exit 2). The engine uses at most 223 tokens (half its context minus one) of the joined text; over that it prints a warning and uses only the first 223 tokens. Works with `--fast`. |

The JSON data file written beside each transcript is defined in `SCHEMA.md`.

**Exit codes:** 0 all done or nothing to do; 1 a file failed or a setup error; 2 another run is active, or bad arguments (missing input, `--fast` with `--speakers`, a missing hotwords file); 130 stopped at once (second Ctrl-C).

**Evening command** (holds the machine awake, lowest priority):

```bash
systemd-inhibit --what=sleep:idle --why="batch transcription" nice -n 19 batch-transcribe
```

### `justfile`

| Recipe | Runs |
| :-- | :-- |
| `just transcribe [flags]` | `uv run transcribe.py` |
| `just night [flags]` | the evening command above |
| `just polish [files] [flags]` | `uv run polish.py` (see Polish) |
| `just version` | `batch-transcribe --version` |

## Polish

A raw transcript is speaker-labelled and punctuated only where the engine put a stop. `polish.py` makes a second pass through a language model and writes two files beside the raw one: `<name>_polished.md` (readable text, speaker turns kept, Pāḷi in italics with diacritics) and `<name>_summary.md` (speakers, numbered topics with times, points to revisit). The raw transcript is never changed.

```bash
just polish                                   # every raw transcript in finished/
just polish "finished/talk.md"                  # one transcript
just polish --course /path/to/course/source    # every transcript with its own day's chapter
just polish --dry-run                          # chunk plan and first prompt, no model call
just polish --force "finished/talk.md"                # rebuild an existing polished file
```

- **Source documents.** The tool always asks which source documents to include (`--sources FILE ...`, or an interactive question when the flag is omitted). Their text goes into every prompt: it gives the language and the idiom to follow, and the correct spelling of names and Pāḷi terms. With `--course DIR` the tool finds them itself: each transcript is matched, by its title, to the chapters of a written course (diacritics, hyphens and punctuation are ignored, so "Sangha" finds "4.6. Saṅgha.md", and "Study of Apples, pears, plums" finds three chapters). With no source document found the tool prints a warning and goes on, so the model falls back on its own knowledge.
- **How it works.** The transcript is cut into chunks of about ten minutes along speaker-block boundaries, so no block is split or lost. Each chunk is polished on its own, then the whole polished text is summarised.
- **The model.** The `pi` command-line agent with `--provider deepseek --model deepseek-flash --thinking off`; the key is the one `pi auth` already holds, so nothing secret sits in this folder. It needs `pi` on the PATH.
- **Speakers.** The labels (`Speaker 1`, `Speaker 2`…) are automatic guesses and stay as given; the summary describes who each speaker seems to be. Different projects have different speakers (a teacher and students, two monks, a crowd), so no role is fixed in advance.
- **Limits.** A question-and-answer recording with many unheard or garbled remarks polishes less cleanly than a talk that has written material to go with it; the summary's "Points to revisit" lists the passages the model could not resolve.
- **Cost.** One call per ten-minute chunk plus one for the summary, per file. `--dry-run` shows the number of chunks before anything is sent.

## Folders

| Folder | Holds |
| :-- | :-- |
| `todo/` | Audio waiting to be transcribed. |
| `finished/` | The transcript `<name>.md` and the audio file, after each file is done. |
| `logs/` | One run log per run (`run-YYYYMMDD-HHMMSS.log`) with full error details. The first line states the process id. |

The folder a file sits in is the only state. A file counts as done only when both its transcript and its audio are in `finished/`.

## Output

```
# Transcript — talk.mp3

*Source: talk.mp3, 59941677 bytes · Transcribed 2026-11-02 · faster-whisper medium · language en · 3 speakers · speaker engine pyannote community-1 · hint none*

**[00:00:05] Speaker 1:** words of the first speaker…
```

Consecutive segments of one speaker are joined into one block of at most 30 seconds. To rename a speaker, find and replace `Speaker 1:` (the colon keeps `Speaker 1:` from touching `Speaker 10:`).

## What each file ends as

The run prints a tally at the end: `done`, `failed`, `skipped`, then one line per file.

- **done**: transcript and audio are in `finished/`. A file marked `recovered` was finished by a later run after a crash between the two steps.
- **failed**: the reason is in the tally. An unexpected error also writes its full traceback to the run log; expected failures (a bad file, a name clash, no disk space) write one line. The file stays in `todo/`. Other files still run.
- **skipped**: not audio, hidden, a symbolic link, changed in the last minute, or still growing. The file stays in `todo/`.
- A file whose name clashes with something already in `finished/` (same name, or the same name without the extension, or the same name in another case) is refused with a message that names the clash. It stays in `todo/` and counts as failed, so the exit code is 1.

Exit codes: 0 all done or nothing to do; 1 a file failed or `finished/` cannot be written; 2 another run is active, or bad arguments; 130 stopped at once.

## Stopping

- **First Ctrl-C:** the current file finishes, no further file starts, the unstarted files stay in `todo/`. The exit code follows the tally (0 unless a file failed).
- **Second Ctrl-C:** stops as soon as the current step lets go: quickly during the speech step, and possibly after a delay during one long speaker-labelling call. The file in progress stays in `todo/`; its work is lost. Temporary files are removed.

## Running overnight by hand

The machine suspends after 15 minutes idle. This line holds it awake while the run lasts and gives the job the lowest priority:

```bash
cd batch-transcribe && systemd-inhibit --what=sleep:idle --why="batch transcription" nice -n 19 uv run transcribe.py
```

Press Ctrl-C once in the morning to finish the current file and stop.

## Speed (one measurement)

One recording of 3746 s (62 minutes), `medium` model, int8, 14 CPU threads, run at `nice -n 19` on a machine with a load average of 12 to 17 (shared with other work), no speaker hint:

| Step | Seconds | Per second of audio |
| :-- | --: | --: |
| convert | 5 | 0.001 |
| speech to text | 1315 | 0.35 |
| speaker labels | 3072 | 0.82 |
| whole file | 4387 | 1.17 |

By this one sample, 8 hours hold about 6.8 hours of audio. An idle machine may be faster. The speaker step measured 0.78 s per second on a separate 8-minute clip.

## Speaker labels: what to expect

- pyannote estimates the number of speakers. In the comparison test on a clip of three speakers with similar voices it found 2 without a hint and 3 with the count given (the count was set in the test script; `--speakers` itself was not run on that clip).
- `--speakers N` applies to the whole run, so files with different speaker counts need separate runs.
- A voice that speaks only a few times may be merged into another speaker.

## Models and login

- Models are stored under `~/.cache/batch-transcribe/` (whisper in `whisper/`, pyannote in `pyannote/`). A model already there loads without any network call; only a missing model is downloaded.
- pyannote needs a free Hugging Face account, acceptance of the terms on `pyannote/speaker-diarization-community-1`, and a saved login: `uvx --from huggingface_hub hf auth login`. The tool uses the token that `hf auth login` saves in the Hugging Face cache, or the `HF_TOKEN` environment variable; it reads no key file of its own. The speaker model loads before the first file, so a missing login stops the run at once instead of after the first file's speech work.

## Tests

```bash
cd batch-transcribe && uv run --no-project --with pytest pytest tests/
```

The tests need no audio library. `tests/check_diarize_contract.py` runs the real speaker engine on one second of silence: `uv run tests/check_diarize_contract.py`.

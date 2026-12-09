# SCHEMA.md — the batch tool's data file

Each transcript `<stem>.md` has a sibling data file `<stem>.json` written by `batch-transcribe`.
The `.md` is the marker of a complete pair: a `.json` without its sibling `.md` is ignored by consumers.
The file is UTF-8 JSON, one top-level key per line, one segment per line, no ASCII escaping.

## Top-level fields

| Field | Type | Meaning |
| :-- | :-- | :-- |
| `schema_version` | integer | `1`. A consumer rejects a `schema_version` it does not know and ignores unknown fields. |
| `tool_version` | string | The `TOOL_VERSION` constant of the producing `transcribe.py` (for example `"2.0"`). |
| `created_utc` | string | Completion time, `YYYY-MM-DDTHH:MM:SSZ`, UTC. |
| `source` | object | What was transcribed. See below. |
| `asr` | object | The speech-to-text run. See below. |
| `speakers` | object | The speaker step. See below. |
| `segments` | array | The raw whisper segments, **not merged** (the 30-second blocks exist only in the `.md`). Empty list is allowed (silent audio). |

## `source`

| Field | Type | Meaning |
| :-- | :-- | :-- |
| `name` | string | The audio file's name as given to the tool. |
| `bytes` | integer | Size in bytes. |
| `duration_s` | float or null | Length in seconds, 3 decimals, from `ffprobe`; null for recordings with no stored length. |
| `sha256` | string | Lower-case SHA-256 of the whole audio file, read in 1 MB pieces. The hash identifies the exact bytes given to the tool; it equals the output of `sha256sum`. |

## `asr`

| Field | Type | Meaning |
| :-- | :-- | :-- |
| `engine` | string | `faster-whisper`. |
| `model` | string | The model name (for example `medium`, or `base.en` with `--fast`). |
| `language` | string | The detected or forced language code. |
| `vad` | boolean | Always true (silence skipping is on). |
| `beam_size` | integer | Always 5. |
| `hotwords` | object or null | null without `--hotwords`; otherwise `entries` (integer), `tokens` (integer), `limit` (integer), `sha256` (string, of the joined text). |

## `speakers`

| Field | Type | Meaning |
| :-- | :-- | :-- |
| `engine` | string | `pyannote community-1`, or `none` with `--fast`. |
| `hint` | integer or null | The `--speakers` value, if given. |
| `found` | integer | Distinct speakers labelled (0 with `--fast`). |

## `segments`

One object per line, keys in this order:

| Field | Type | Meaning |
| :-- | :-- | :-- |
| `start` | float | Rounded to 2 decimals. |
| `end` | float | Rounded to 2 decimals; never below `start` after rounding. |
| `speaker` | string or null | `Speaker N`, or null with `--fast`. |
| `text` | string | Stripped, newlines replaced by a space. |

## Conversion to a plain timestamped line

Each segment becomes one line, no header, no speaker text:

```
[{start:.2f}s -> {end:.2f}s] {text}
```

For example the segment `{"start": 0.3, "end": 7.3, "speaker": "Speaker 1", "text": "We're about a week in"}` becomes:

```
[0.30s -> 7.30s] We're about a week in
```

## Worked example

```json
{
"schema_version": 1,
"tool_version": "2.0",
"created_utc": "2026-11-03T00:00:00Z",
"source": {"name":"clip-60s.wav","bytes":5760078,"duration_s":60.0,"sha256":"b08a21b3e417d5ecc9e41f98ab4c7f1332500c4077e1445e84e931ce3bab3787"},
"asr": {"engine":"faster-whisper","model":"medium","language":"en","vad":true,"beam_size":5,"hotwords":null},
"speakers": {"engine":"pyannote community-1","hint":null,"found":2},
"segments": [
{"start":0.3,"end":7.3,"speaker":"Speaker 1","text":"We're about a week into working with com"},
{"start":74.22,"end":75.22,"speaker":"Speaker 2","text":"Yes."}
]
}
```

(The full sample used by the tests is `tests/sample.json`.)

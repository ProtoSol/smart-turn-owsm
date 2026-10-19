# Data generation methodology

How the training and test data behind OWSM Smart Turn ver2 was built. The model targets
**Indian languages + English**, so this covers the regional-language data I created.

The English / v3.2 portion is **not mine**: it is the upstream
[Pipecat Smart Turn](https://github.com/pipecat-ai/smart-turn) dataset (BSD-2-Clause,
© Daily). Download it from [pipecat-ai/datasets](https://huggingface.co/pipecat-ai/datasets)
and cite Smart Turn when using it.

## What was used

| Stage | Tool |
|-------|------|
| Utterance generation | OpenRouter LLM (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`) |
| Speech synthesis | Sarvam AI text-to-speech (`bulbul:v2`), multiple speakers |
| Dataset format | Hugging Face on-disk datasets, Smart Turn schema |

## Methodology

### 1. Utterance generation

For each target language (`tel`, `tam`, `kan`, `mal`, `guj`, `hin`, `ben`, `mar`, `eng`) I
prompted an LLM for utterances that either **end a turn** (`endpoint_bool = true`) or
**leave it open** (`endpoint_bool = false`). Prompts were tuned to:

- balance labels **50:50** complete / incomplete;
- size each utterance to ~8–15 s of speech using per-language words-per-minute;
- sound like natural speech (hesitations, self-corrections, optional filler words mid /
  at the end), not form-filling;
- keep concrete details (numbers, addresses, IDs) sparse and fictional.

Targets were ~12,000 train / 1,200 test utterances per language, stored as JSONL with the
text and labels.

### 2. Speech synthesis

The utterances were synthesised with the Sarvam TTS API, cycling through several speakers
per language, one WAV per utterance. Generation was resumable: a per-batch progress file
tracked the last completed sentence so interrupted runs continued where they stopped.

### 3. Dataset assembly

The synthesised samples were converted into Hugging Face on-disk datasets and merged with
the upstream v3.2 splits into a single training set and a single test set.

Every sample uses the Smart Turn schema:

| Field | Meaning |
|-------|---------|
| `audio` | 16 kHz mono waveform |
| `id` | unique id |
| `language` | ISO-639-3 code (`tel`, `tam`, `kan`, `mal`, `guj`, `hin`, `ben`, `mar`, `eng`) |
| `endpoint_bool` | `true` = speaker finished their turn |
| `midfiller` / `endfiller` | filler word present mid / at end of utterance |
| `synthetic` | `true` for TTS audio |
| `spoken_text` | transcript (or `null`) |
| `dataset` | source name |

Labels are balanced 50:50 complete / incomplete, and audio is truncated to the last 8 s.

> The datasets themselves are not distributed with this repository.

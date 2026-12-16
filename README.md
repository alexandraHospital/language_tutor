# Language Tutor
Language Tutor is an AI-powered open-source application for practicing speaking foreign languages. Designed with privacy in mind, it keeps user data local and does not send it to external services. It uses lightweight models that can run either CPU-only or on a GPU, depending on the user's setup.

Language Tutor can provide a feedback stored in a markdown file.

## Setting environment
Clone the projet and create environment:
```bash
cd language_tutor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt 
```

## Installing Whisper
This project uses whisper.cpp for local speech-to-text transcription.
### 1. Clone whisper.cpp

```bash
cd /your/favorite/path/to/models
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
```

### 2. Download a whisper model
This project uses the tiny model by default:
```bash
sh ./models/download-ggml-model.sh tiny
```
The model will be downloaded as:
```bash
./models/ggml-tiny.bin
```

### 3. Build whisper.cpp
```bash
cmake -B build -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF
cmake --build build -j --config Release
```

The Whisper CLI will then be available at:
```bash
build/bin/whisper-cli
```

`-DBUILD_SHARED_LIBS=OFF` links `libwhisper` and `libggml` statically into `whisper-cli`. Without it, the default build produces shared libraries (`libwhisper.so.1`, `libggml*.so`) that the CLI cannot find at runtime, failing with `cannot open shared object file: libwhisper.so.1`. `-DGGML_OPENMP=OFF` avoids a runtime dependency on `libgomp`, which is not installed on every system.

Always build whisper.cpp on the machine where Language Tutor runs: the produced binary is linked against the local system libraries and will not run on a machine with an older glibc.

## Installing Ollama
This project uses [Ollama](https://ollama.com/) to run the language model locally.

Ollama allows you to run LLMs directly on your computer without sending your conversations to an external API when using local models. Its local API is available at `http://localhost:11434`.

### 1. Install Ollama
Install Ollama with:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Then verify the installation:

```bash
ollama -v
```
### 2. Start Ollama

If Ollama is not already running as a system service, start it with:

```bash
ollama serve
```

Keep this terminal open while using the application.

If Ollama is installed as a systemd service, you can instead check its status with:

```bash
systemctl status ollama
```

and start it with:

```bash
sudo systemctl start ollama
```

Ollama exposes its local API on:

```text
http://localhost:11434
```

### 3. Choose your favorite LLM
Depending on your machine's hardware capabilities, you can choose either a lightweigted model for lower resource usage and a larger model for better performance.

Models can be downloaded with:

```bash
ollama pull <model>
```

You can then check the models installed on your computer with:

```bash
ollama list
```

## Using an external API

The application can also be configured to use an external LLM API instead of a local model.

For example, you can connect it to providers such as Mistral AI or OpenAI, depending on the API implementation you choose.

When using an external provider, **your data is no longer processed exclusively on your local machine**. Any data sent to the provider is subject to the provider's own terms of service, privacy policy, data retention policies, and usage restrictions.

:warning: **Make sure you review the provider's terms and privacy policy before using an external API, especially if you are sending sensitive or personal information.** :warning:

Using an external API provider is configured through a `.env` file and a command-line option. See the **Environement variables** and **Usage** sections for more details.


## Piper

Language Tutor can read the tutor's answers out loud with [Piper](https://github.com/OHF-Voice/piper1-gpl), a local text-to-speech engine designed to run fast on CPU. Reading is disabled by default: enable it with `--voice` at startup, or toggle it at any time during a session with the `/voice` command.

### 1. Download a voice

A Piper voice is a pair of files, `<voice>.onnx` and `<voice>.onnx.json`, that must sit together in the voices directory (by default `./models/piper/`).

The easiest way to get one is the downloader shipped with `piper-tts` (installed with the project): it fetches both files at once.

```bash
source .venv/bin/activate
python3 -m piper.download_voices en_GB-northern_english_male-medium --download-dir models/piper
```

A voice name follows the pattern `<language>_<region>-<name>-<quality>`, for example `fr_FR-siwis-medium` (a medium-quality French voice) or `en_US-lessac-medium`. To discover the available voices, run the same command without arguments:

```bash
python3 -m piper.download_voices
```

To download a voice manually instead, the files live on [huggingface.co/rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) under `<language>/<language>_<region>/<name>/<quality>/`:

```bash
mkdir -p models/piper
cd models/piper
base=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/northern_english_male/medium
wget ${base}/en_GB-northern_english_male-medium.onnx
wget ${base}/en_GB-northern_english_male-medium.onnx.json
```

The voice used by default for each practice language:

| Language   | Default voice                     |
| ---------- | --------------------------------- |
| English    | `en_GB-northern_english_male-medium` |
| French     | `fr_FR-siwis-medium`              |
| Spanish    | `es_ES-carlfm-x_low`              |
| German     | `de_DE-thorsten-medium`           |
| Italian    | `it_IT-riccardo-x_low`            |
| Portuguese | `pt_BR-faber-medium`              |

To use another voice, pass it to `--piper_voice`, either as a file name inside the voices directory or as a path:

```bash
python3 tutor.py --voice --piper_voice fr_FR-upmc-medium.onnx
```

### 2. Practice with the voice on

```bash
python3 tutor.py --voice
```

Answers are displayed and then read out loud. Only the tutor's answers are spoken: the `/feedback` review stays written. Markdown markers in answers (bold, headings, links...) are stripped before synthesis so they are not spelled out.

Playback uses `aplay`, the counterpart of `arecord` used for recording. A `Ctrl+C` while the tutor is speaking only stops the reading: the session continues, like stopping a recording.

The voice model is loaded once per session (a few seconds). Synthesis then runs roughly in real time on CPU, and nothing is loaded at all while reading is disabled.

## Environement variables


The application uses a `.env` file to configure the LLM provider and the Whisper model.

| Variable                     | Description                                                                                                                                                 |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BASE_URL`                   | Base URL of the LLM provider API. For a local Ollama instance, use `http://127.0.0.1:11434/v1`. For an external provider, use the provider's API base URL.  |
| `API_KEY`                    | API key used to authenticate with the selected external provider. This variable is not required when using Ollama locally, depending on your configuration. |
| `DEFAULT_WHISPER_PATH` | Path to the Whisper directory used for speech transcription, for example `/path/to/whisper.cpp`.                                                  |
| `DEFAULT_PIPER_PATH`   | Path to the Piper voices directory, where the `<voice>.onnx` and `<voice>.onnx.json` files live (default: `./models/piper`).                        |


## Usage
```bash
python3 tutor.py --help
usage: tutor.py [-h] [--api {mistral,openai,ollama,opencode}] [--model MODEL] [--device DEVICE] [--whisper_path WHISPER_PATH] [--whisper_model WHISPER_MODEL]
                [--language {fr,en,es,de,it,pt}] [--tutor_prompt TUTOR_PROMPT] [--feedback_prompt FEEDBACK_PROMPT] [--followup] [--briefing_file BRIEFING_FILE]
                [--voice] [--piper_path PIPER_PATH] [--piper_voice PIPER_VOICE] [--threads THREADS] [--logs_dir LOGS_DIR] [--high_quality]

Practice speaking a language with a local Whisper model and AI.

options:
  -h, --help            show this help message and exit
  --api {mistral,openai,ollama,opencode}
                        LLM API
  --model MODEL         Name of the LLM model to use (e.g., 'qwen3.5:2b', 'open-mistral-7b', llama3.2:3b). Check if model is available on the API (ollama or
                        external) you use on "api" option.
  --device DEVICE       ALSA audio device for capture (e.g., 'plughw:0,7'). Use 'arecord -l' to list devices.
  --whisper_path WHISPER_PATH
                        Path to the whisper.cpp directory, for example /path/to/whisper.cpp
  --whisper_model WHISPER_MODEL
                        Whisper model file, by default /path/to/whisper.cpp/models/.
  --language {fr,en,es,de,it,pt}
                        Language for transcription (e.g., 'en' for English, 'fr' for French).
  --tutor_prompt TUTOR_PROMPT
                        Path to the tutor system prompt file (default: './tutor_system_prompt.txt').
  --feedback_prompt FEEDBACK_PROMPT
                        Path to the feedback system prompt file (default: './feedback_system_prompt.txt').
  --followup            Follow up on the most recent briefing for this language: the tutor remembers previous topics and suggests the previous priority
                        exercises.
  --briefing_file BRIEFING_FILE
                        Path to a specific briefing file to follow up on (overrides --followup lookup).
  --voice               Read tutor answers out loud with Piper (can be toggled with /voice).
  --piper_path PIPER_PATH
                        Directory containing the Piper voice files (default: './models/piper').
  --piper_voice PIPER_VOICE
                        Piper voice to use: a file name inside the Piper directory, or a path to a voice file (default: one voice per language).
  --threads THREADS     Number of CPU threads to use for Whisper.
  --logs_dir LOGS_DIR   Root directory for session logs, stored per language in <logs_dir>/<language> (default: './logs').
  --high_quality        Enable high-quality mode (slower but more accurate transcription).
```

### Following up on a previous session

When the learner asks for feedback, the session produces two files: the readable feedback (`session_..._feedback.md`) and a briefing (`session_..._briefing.md`), a short machine-oriented file written for the AI conversation partner of the next session.

Session logs are stored per language in `<logs_dir>/<language>/` (for example `./logs/en/` for English), so sessions in different languages never mix.

To let the tutor continue where the previous session ended, start it with `--followup`:

```bash
python3 tutor.py --followup
```

The tutor loads the most recent non-empty briefing for the current language and uses it as background memory: it naturally refers to previously discussed topics, remembers the learner's personal context, and proposes the previous priority exercises (for example: retelling a story while keeping everything in past tense).

To follow up from a specific briefing file instead of the latest one:

```bash
python3 tutor.py --briefing_file logs/en/session_20261110_141253_briefing.md
```

When a follow-up is active, the feedback generated at the end of the session also compares the learner's progress with the previous session's priorities.

If no briefing exists yet (for example, sessions recorded before this feature), the tutor warns and simply starts a fresh session, as if it were launched without `--followup`. The first briefing is created the first time `/feedback` is run.

:warning: **This feature is meant to be used with capable LLMs.** The briefing is generated in the same call as the feedback and must be separated from it by a strict delimiter, and the follow-up conversation relies on the model staying a natural conversation partner while using the previous session's notes. Small models (e.g., llama3.2:3b) may omit the delimiter — the briefing is then not saved and a warning is displayed, so simply run `/feedback` again — or produce low-quality briefings and clumsy follow-ups. Prefer a larger model (e.g., `qwen3.5`, `open-mistral-7b`, `llama3.1:8b`) when using `--followup` or `--briefing_file`. :warning:

## Tests

The test suite uses pytest, and the heavy application dependencies (ollama, mistralai, openai, piper) are stubbed in `tests/conftest.py`, so only pytest itself is needed:

```bash
pip install pytest
pytest -q
```

## Code quality

The project uses [ruff](https://docs.astral.sh/ruff/) for linting and formatting, configured in `pyproject.toml`. Both checks must pass before every commit:

```bash
ruff check .
ruff format --check .
```

`ruff format .` applies the formatting, and `ruff check --fix .` fixes the automatically fixable lint errors.

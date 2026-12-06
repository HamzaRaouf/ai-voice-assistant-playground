# AI Voice Assistant Playground

A voice assistant that runs on your own computer. Talk to a local AI model, hear it answer, transcribe speech, and turn text into downloadable audio.

## Screenshots

### Text Chat
![Text Chat](screenshots/text_chat.png)

### Create Audio File: write your text and choose a voice
![Create Audio File: choose a voice](screenshots/create_audio_voices.png)

### Create Audio File: listen, download and see recent audio
![Create Audio File: result and recent audio](screenshots/create_audio_result.png)

## Features

| Mode | What it does |
|---|---|
| Voice Message | Record a question and hear the answer. Send or cancel the recording |
| Type & Listen | Type a message and hear the reply |
| Text Chat | Chat with the AI model |
| Speech to Text | Turn speech into text |
| Live Call | Hands-free talk with interruption and mute |
| Create Audio File | Type text, choose a voice engine and voice, generate and download a WAV file |

## Built with open tools

[Ollama](https://ollama.com), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (speech to text), [Silero VAD](https://github.com/snakers4/silero-vad) (speech detection), [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (text to speech), optional [Kokoro](https://github.com/thewh1teagle/kokoro-onnx), Python WebSockets, HTML, JavaScript and Tailwind CSS. Each tool and model has its own license.

## Requirements

- macOS or Windows 10/11
- Python 3.12 (recommended)
- Git
- 16 GB RAM recommended
- About 15 GB of free disk space for libraries and models
- Internet for installation, first-time model downloads, and the page styling
- A microphone, and ideally headphones

> Developed on macOS. The Windows steps have not been fully tested yet. Reports and fixes are welcome.

## 1. Get the code

To contribute, first click **Fork** on GitHub, then clone your fork (replace `YOUR-USERNAME`):

```bash
git clone https://github.com/YOUR-USERNAME/ai-voice-assistant-playground.git
```

To only use the project, clone it directly:

```bash
git clone https://github.com/HamzaRaouf/ai-voice-assistant-playground.git
```

Then open the folder:

```bash
cd ai-voice-assistant-playground
```

## 2. Install system tools

### macOS

Install [Homebrew](https://brew.sh) if you do not have it, then:

```bash
brew install python@3.12 portaudio git
```

### Windows

Install these, either from their websites or with `winget` in PowerShell:

```powershell
winget install Python.Python.3.12
```

```powershell
winget install Git.Git
```

During a manual Python installation, tick **Add python.exe to PATH**. Open a new PowerShell window afterwards.

## 3. Create and activate a virtual environment

### macOS

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run this once in the same window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

You should now see `(.venv)` at the start of the line. Activate it again every time you open a new terminal.

## 4. Install the Python libraries

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

This downloads large packages such as PyTorch, so it can take a while. macOS-only packages are skipped on Windows automatically.

## 5. Install Ollama and download the language model

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and open it. Use a recent version.
2. Download the default model (about 7 GB):

```bash
ollama pull nemotron-3.5-bolt:e4b
```

3. Check that it is listed:

```bash
ollama list
```

To use another model, pull it and set `OLLAMA_LLM` in a `.env` file (see Configuration).

## 6. Speech models

You do not need to download these by hand. On first use the app downloads and caches:

- the **faster-whisper** speech recognition model (`medium` by default, about 1.5 GB)
- the **Pocket TTS** voice model

Silero VAD is installed with the Python libraries.

## 7. Run the project

You need two terminals, both inside the project folder, with the Ollama app open.

**Terminal 1: voice server** (activate the virtual environment first)

```bash
python voice_server.py
```

**Terminal 2: web page**

```bash
python -m http.server 8000 --bind 127.0.0.1
```

On macOS, use `python3` in the second terminal if you did not activate the environment there.

Open [http://localhost:8000/voice_client_pro.html](http://localhost:8000/voice_client_pro.html). The page connects automatically. Allow microphone access when the browser asks.

Press `Ctrl + C` in both terminals to stop.

## Using the app

Pick a mode in the left sidebar.

- **Voice Message / Speech to Text:** click the microphone, speak, then click **Send**. **Cancel** or `Esc` discards the recording.
- **Type & Listen / Text Chat:** type a message and click **Send**.
- **Live Call:** click **Start Call** and talk. Speak over the assistant to interrupt it. Use **Mute** or **End Call** when needed.
- **Create Audio File:** type up to 3000 characters, choose the engine and voice, click **Generate Audio**, then play or **Download WAV**. Tap the play icon on a voice to hear a sample first. The last 20 clips are saved in your browser under **Recent audio**.
- **Settings (gear icon):** change the assistant's voice engine, voice and maximum recording time.

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for sample questions.

## Configuration

Optional. Create a file named `.env` in the project folder:

```env
OLLAMA_LLM=nemotron-3.5-bolt:e4b
WHISPER_MODEL_SIZE=small
POCKET_TTS_VOICE=alba
```

`WHISPER_MODEL_SIZE` can be `tiny`, `base`, `small`, `medium` or `large`. Smaller is faster and less accurate. Never commit `.env`.

## Optional: Kokoro voice engine

Pocket TTS works without this. To add Kokoro:

1. Install it:

```bash
pip install kokoro-onnx
```

2. Download `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [kokoro-onnx model files release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).
3. Put both files in the `voice_assistant/` folder.
4. Restart the voice server.

These steps have not been tested with the pinned library versions.

## Troubleshooting

| Problem | What to try |
|---|---|
| Page shows Disconnected | Check that `voice_server.py` is running (port 8765) |
| No AI reply | Open Ollama and check `ollama list` shows your model |
| `PyAudio` fails to install on macOS | Run `brew install portaudio`, then install again |
| Microphone not working | Allow it in the browser and in system privacy settings |
| Assistant interrupts itself | Use headphones |
| Slow replies | Use `WHISPER_MODEL_SIZE=small` or a smaller language model |
| Old screen after an update | Hard refresh: `Cmd + Shift + R` or `Ctrl + F5` |

## Project structure

```
voice_server.py          WebSocket voice server
voice_client_pro.html    Web interface
voice_assistant/         Speech to text, language model and text to speech
vad_stt_llm_tts.py       Standalone terminal assistant
tests/                   Unit tests
docs/                    Demo script and notes
requirements.txt         Python libraries
```

## Known limitations

- Speech recognition in the web app is set to English.
- Only a short conversation history is kept.
- Tool calling is not handled by the web voice server.

## Contributing

1. Fork the repository.
2. Create a branch: `git checkout -b feature/my-change`
3. Make your change and run the tests: `python -m unittest discover -s tests`
4. Commit and push your branch.
5. Open a pull request.

Good first areas: more languages, longer memory, faster replies, Windows testing.

## License

MIT. See [LICENSE](LICENSE). Third-party tools and models are covered by their own licenses.

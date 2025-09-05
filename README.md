# Voice Assistant - Local AI Voice to Voice Interface

A sophisticated, locally-running voice assistant that enables natural voice conversations with AI models through advanced speech recognition, language processing, and text-to-speech capabilities.

![Voice Assistant Interface](https://via.placeholder.com/800x400/1e293b/60a5fa?text=Voice+Assistant+Interface)

## 🚀 Project Motivation

In today's digital age, voice interaction has become the most natural and intuitive way to communicate with technology. This project was born from the vision to create a seamless, privacy-focused voice interface that brings AI conversations to life through natural speech.

Our Core Vision:

- **Natural Communication**: Transform how users interact with AI by enabling voice-to-voice conversations
- **Privacy First**: Keep all processing local, ensuring your conversations stay private
- **Seamless Experience**: Create an interface so natural that users forget they're talking to a machine
- **Accessibility**: Make AI technology accessible to everyone, regardless of typing ability or technical expertise

Why Voice Matters: Voice interaction eliminates the barriers between human thought and AI response. It's faster than typing, more natural than clicking, and enables a truly conversational experience that feels like talking to a knowledgeable friend. Whether you're cooking, driving, or simply prefer speaking, this assistant adapts to your lifestyle.

## ✨ Key Features

### 🎯 Voice Activity Detection (VAD) - Interruption Support
- Real-time Speech Detection: Advanced VAD technology continuously monitors audio input
- Instant Interruption: Users can interrupt the AI's response at any time by simply starting to speak
- Natural Conversation Flow: Enables dynamic, human-like conversations without waiting for responses
- Smart Audio Management: Automatically handles audio playback interruption and resumption

### 🗣️ Speech-to-Text (STT)
- Local Processing: Powered by Faster Whisper for offline transcription
- High Accuracy: State-of-the-art speech recognition with minimal latency
- Multi-language Support: Handles various languages and accents
- Real-time Streaming: Processes audio as it's being spoken

### 🧠 AI Language Model Integration
- Ollama Support: Seamlessly integrates with local Ollama models
- Multiple Model Options: Support for various open-source LLMs (GPT-OSS, Llama, Mistral, etc.)
- Local Processing: All AI processing happens on your device
- Customizable Responses: Tailor the AI's personality and capabilities

### 🔊 Text-to-Speech (TTS)
- Kokoro Voice Engine: High-quality, natural-sounding voice synthesis
- Local Processing: No cloud dependencies for voice generation
- Voice Customization: Multiple voice options and customization parameters
- Low Latency: Fast response times for natural conversation flow

### 🎵 Advanced Audio Management
- Multi-threaded Processing: Efficient handling of concurrent audio operations
- Process Management: Intelligent management of AI and TTS processes
- Audio Device Support: Automatic detection and configuration of audio devices
- Quality Optimization: Optimized audio settings for clear communication

## 🏗️ Project Structure

```
voice-assistant/
├── 📁 client/                      # Web client interface
│   ├── index.html                 # Simple streaming client
│   ├── script.js                  # Client-side JavaScript
│   └── style.css                  # Client styling
├── 📁 server/                     # FastAPI WebSocket server
│   ├── __pycache__/              # Python cache files
│   ├── agent_handler.py          # Agent handling logic
│   ├── config.py                 # Server configuration
│   ├── connection_manager.py     # WebSocket connections
│   ├── main.py                   # Server entry point
│   └── requirements.txt          # Server dependencies
├── 📁 voice_assistant/           # Core voice processing modules
│   ├── __pycache__/              # Python cache files
│   ├── api_key_manager.py        # API key management
│   ├── audio.py                  # Audio recording and playback
│   ├── config.py                 # Configuration management
│   ├── kokoro-v1.0.onnx          # TTS model file
│   ├── local_stt.py              # Local STT implementation
│   ├── local_tts.py              # Local TTS implementation
│   ├── local_tts_generation.py   # TTS generation utilities
│   ├── response_generation.py    # AI response generation
│   ├── text_to_speech.py         # Text-to-speech synthesis
│   ├── transcription.py          # Speech-to-text processing
│   ├── utils.py                  # Utility functions
│   └── voices-v1.0.bin           # Voice configuration file
├── 🎯 vad_stt_llm_tts.py         # Standalone voice assistant
├── 🔄 voice_server.py            # WebSocket voice server
├── 🌐 voice_client_pro.html       # Professional web client interface
├── 📊 process_manager.py          # Process management system
├── 🧵 thread_monitor.py           # Thread monitoring utilities
├── 📋 requirements.txt            # Python dependencies
├── 🎧 list_audio_devices.py       # Audio device detection
├── 🧪 test_audio_conversion.py   # Audio testing utilities
└── 📚 README.md                   # This file
```

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.10 or above (Python 3.11+ recommended)
- macOS 12 Monterey or later (for macOS users)
- Windows 10/11 (for Windows users)
- Linux (Ubuntu 20.04+ recommended)
- 16GB RAM minimum (32GB+ recommended for optimal performance)
- 4 ~ 20 GB free disk space for models and dependencies depends upon LLM

### Step 1: Install Ollama
Download Ollama: Visit https://ollama.com/download

Install for your platform:
- **macOS**: Download the .dmg file and follow installation prompts
- **Windows**: Download the .exe installer
- **Linux**: Follow the curl installation command provided

Verify Installation: Open terminal/command prompt and run:
```bash
ollama --version
```

### Step 2: Download AI Language Model
Choose a Model: Visit https://ollama.com/search to browse available models

Download Model: Run the appropriate command for your chosen model:

#### Popular Options:
```bash
# GPT-OSS (Recommended for reasoning and coding)
ollama run gpt-oss

# Llama 3.1 (Good balance of performance and speed)
ollama run llama3.1

# Mistral (Fast and efficient)
ollama run mistral

# DeepSeek (Excellent for coding tasks)
ollama run deepseek-coder
```

Wait for Download: The first run will download the model (this may take several minutes depending on your internet speed)

### Step 3: Clone and Setup Project
Clone Repository:
```bash
git clone <your-repo-url>
cd voice-assistant
```

Create Virtual Environment (Recommended):
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

Install Dependencies:
```bash
pip install -r requirements.txt
```

### Step 4: Download TTS Model Files
The project uses Kokoro for high-quality text-to-speech. Download the required model files:

```bash
# Download Kokoro ONNX model
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx

# Download voice configuration file
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

**Note**: If you don't have wget installed:
- **macOS**: Install via Homebrew: `brew install wget`
- **Windows**: Use PowerShell: `Invoke-WebRequest -Uri "URL" -OutFile "filename"`
- **Linux**: Usually pre-installed

### Step 5: Configure Audio
Check Audio Devices:
```bash
python list_audio_devices.py
```

Update Configuration: Edit `voice_assistant/config.py` with your preferred audio settings

### Step 6: Run the Application

#### Option 1: Web Interface (Recommended)
Start the WebSocket server:
```bash
python voice_server.py
```

In another terminal, start the HTTP server:
```bash
python -m http.server 8000
```

Open your browser and navigate to:
```
http://localhost:8000/voice_client_pro.html
```

#### Option 2: Standalone Application
```bash
python vad_stt_llm_tts.py
```

**First Run Notes:**
- The application will download additional models on first startup
- This may take 5-10 minutes depending on your internet connection
- Subsequent runs will be much faster

## 🎮 Usage

### Basic Operation
1. Start the Application: Run the WebSocket server and open the client in browser
2. Wait for Initialization: Models will load (indicated by status messages)
3. Speak Naturally: Begin your conversation with the AI
4. Interrupt When Needed: Simply start speaking to interrupt the AI's response

### Voice Commands
- **Natural Conversation**: Ask questions, request help, or engage in casual chat
- **Task Assistance**: Get help with coding, writing, or problem-solving
- **Information Queries**: Ask about current events, science, or any topic

### Interruption Feature
The Voice Activity Detection (VAD) system enables natural conversation flow:
- **Automatic Detection**: System continuously monitors for speech input
- **Instant Response**: Interrupt AI responses by starting to speak
- **Seamless Transition**: No need to wait for AI to finish speaking

## ⚙️ Configuration

### Audio Settings
Edit `voice_assistant/config.py` to customize:
- Sample Rate: Audio quality and processing speed
- Chunk Size: Audio buffer management
- Device Selection: Input/output audio devices
- VAD Sensitivity: Speech detection sensitivity

### Model Selection
Choose different Ollama models based on your needs:
- **Performance**: Larger models (70B+) for complex reasoning
- **Speed**: Smaller models (7B-13B) for faster responses
- **Specialization**: Coding models for development tasks

## 🔧 Troubleshooting

### Common Issues

#### Audio Not Working:
```bash
# Check microphone permissions
# Verify audio device selection
python list_audio_devices.py
```

#### Model Download Issues:
- Ensure stable internet connection
- Check available disk space
- Verify Ollama installation

#### Performance Issues:
- Close unnecessary applications
- Ensure adequate RAM (8GB+)
- Consider using smaller models

#### WebSocket Connection Issues:
- Ensure `voice_server.py` is running on port 8765
- Check that HTTP server is running on port 8000
- Verify browser can access localhost

### Getting Help
- Check the Issues page
- Review project documentation
- Consult troubleshooting guides

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help:

### Contribution Process
1. Fork the Repository: Click the "Fork" button on GitHub
2. Create Feature Branch:
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. Make Changes: Implement your improvements
4. Commit Changes:
   ```bash
   git commit -m 'Add amazing feature'
   ```
5. Push to Branch:
   ```bash
   git push origin feature/amazing-feature
   ```
6. Open Pull Request: Create a PR with detailed description

### Areas for Contribution
- Audio Processing: Improve VAD, noise reduction, audio quality
- Model Integration: Add support for more AI models
- User Interface: Enhance the web client experience
- Documentation: Improve guides and examples
- Testing: Add comprehensive test coverage
- Performance: Optimize processing speed and memory usage

### Code Standards
- Follow PEP 8 Python style guidelines
- Add type hints where appropriate
- Include docstrings for new functions
- Write tests for new features
- Update documentation as needed

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

```
MIT License

Copyright (c) 2025 Voice Assistant Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 🙏 Acknowledgments

- **Ollama Team**: For providing the local AI model infrastructure
- **Faster Whisper**: For efficient speech recognition
- **Kokoro Team**: For high-quality text-to-speech synthesis
- **Open Source Community**: For the amazing tools and libraries that make this possible

## 📞 Support

- **GitHub Issues**: Report bugs or request features
- **Discussions**: Join community discussions
- **Wiki**: Check our documentation wiki

---

## 🖼️ Adding Interface Images

To add images of your client interface to the README:

1. **Take Screenshots** of your `voice_client_pro.html` interface in different states:
   - Initial loading screen
   - Mode selection screen
   - Active conversation screen
   - Settings panel

2. **Save Images** in a `docs/images/` or `screenshots/` folder:
   ```
   voice-assistant/
   ├── screenshots/
   │   ├── interface-main.png
   │   ├── interface-conversation.png
   │   └── interface-settings.png
   ```

3. **Update README** with image links:
   ```markdown
   ![Main Interface](screenshots/interface-main.png)
   ![Active Conversation](screenshots/interface-conversation.png)
   ```

4. **Host Images**: You can host images on:
   - GitHub repository (recommended)
   - Imgur or similar image hosting service
   - Replace the placeholder image URL with your actual image URLs

**Example Image Links:**
```markdown
![Voice Assistant Interface](https://raw.githubusercontent.com/yourusername/voice-assistant/main/screenshots/interface-main.png)
```

---

**🎉 Happy Voice Chatting! Your AI assistant is ready for natural conversations.**

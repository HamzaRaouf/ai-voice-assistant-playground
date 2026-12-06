# Demo Script (about 7 minutes)

## Before you start
- Open the Ollama app, then start `python voice_server.py` and `python -m http.server 8000`.
- Ask one question in each mode before the audience arrives, so the models are already loaded.
- Use headphones, and sit somewhere quiet.
- Keep questions short. The assistant remembers only the last few messages.
- Do not ask for live data (weather, news, stock prices). The web app has no internet tools.

## Opening line
"This is a voice assistant built with open-source tools. With the default setup, speech
recognition, the AI model and the voice all run on this computer."

## 1. Text Chat
- "Explain what a voice assistant is in two sentences."
- "Give me three ideas for a weekend project."
- "Write a polite email asking for one day of leave."

## 2. Type & Listen
- "Tell me a short motivational quote."
- "Explain cloud computing to a ten year old."

## 3. Voice Message (click the mic, speak, press Send)
- "What is your name?"
- "Your name is Sara." then "What is your name?"
- "Give me two tips to improve my English speaking."
- Record something, then press **Cancel** to show nothing is sent.

## 4. Live Call (hands-free)
1. "Hello, can you hear me?"
2. "I have a job interview tomorrow. Ask me one question."
3. Answer it, then say: "How can I improve that answer?"
4. While it is speaking, start talking: "Stop, tell me a joke instead."
5. Press **Mute**, then **End Call**.

## 5. Speech to Text
Read aloud: "Today we discussed the project plan. The first version will be ready next Friday."

## 6. Create Audio File
- Paste: "Welcome to our demo. This audio was generated on my own computer."
- Generate it, play it, switch to another voice, generate again, then download.

## Closing line
"The code is public. You are welcome to try it, report problems and contribute."

## If something goes wrong
| Problem | Quick fix |
|---|---|
| Status shows Disconnected | Check that `voice_server.py` is still running |
| No reply | Check that Ollama is open and the model is downloaded |
| It interrupts itself | Use headphones |
| Slow reply | Ask a shorter question |

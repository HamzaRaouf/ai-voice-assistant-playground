# server.py
import io
import asyncio
import logging
from collections import deque

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydub import AudioSegment

from silero_vad import load_silero_vad

# Imports from your project
from voice_assistant.transcription import transcribe_audio_from_buffer
from voice_assistant.response_generation import generate_response
from voice_assistant.text_to_speech import text_to_speech
from voice_assistant.config import Config
from voice_assistant.text_to_speech import text_to_speech_buffer

# MODIFIED: Import both key functions
from voice_assistant.api_key_manager import get_transcription_api_key, get_response_api_key,get_tts_api_key

logging.basicConfig(level=logging.INFO)

# --- Constants ---
SAMPLE_RATE = 16000
CHUNK_SIZE = 512
VAD_THRESHOLD = 0.6
CONSECUTIVE_SPEECH = 3
SILENCE_TAIL_FRAMES = 10  
PRE_BUFFER_SECONDS = 1.5
PRE_BUFFER_SIZE = int(PRE_BUFFER_SECONDS * SAMPLE_RATE)

# --- Load VAD ---
vad_model = load_silero_vad()
vad_model.eval()

# --- FastAPI ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Helpers ---
def int16_bytes_to_float32(arr_b: bytes) -> np.ndarray:
    data_i16 = np.frombuffer(arr_b, dtype=np.int16)
    return (data_i16.astype(np.float32)) / 32767.0

def float32_to_mp3_buffer(audio_f32: np.ndarray, sr: int = SAMPLE_RATE) -> io.BytesIO:
    audio_i16 = (np.clip(audio_f32, -1.0, 1.0) * 32767).astype(np.int16)
    seg = AudioSegment(
        audio_i16.tobytes(), frame_rate=sr, sample_width=2, channels=1
    )
    buf = io.BytesIO()
    seg.export(buf, format="mp3", bitrate="128k")
    buf.seek(0)
    return buf

# --- Worker Tasks ---

async def llm_worker(
    llm_queue: asyncio.Queue,
    tts_queue: asyncio.Queue,
    ws: WebSocket,
    chat_history: list # <-- Pass the history list to the worker
):
    """
    Asynchronously gets transcribed text, generates a response from the LLM,
    sends the text response back to the client, and queues the text for TTS.
    """
    logging.info("LLM worker started")
    while True:
        try:
            text = await llm_queue.get()
            if text is None:
                break

            logging.info(f"LLM input: {text}")

            # 1. Append the user's message to the chat history
            chat_history.append({"role": "user", "content": text})

            # 2. Get the necessary API key
            response_api_key = get_response_api_key()

            # 3. Call generate_response with all required arguments
            response = await asyncio.to_thread(
                generate_response,
                Config.RESPONSE_MODEL,
                response_api_key,
                chat_history,
                Config.LOCAL_MODEL_PATH
            )

            if response:
                logging.info(f"LLM output: {response}")
                # 4. Append the assistant's response to maintain context for the next turn
                chat_history.append({"role": "assistant", "content": response})
               
                await ws.send_text(f"llm_response: {response}")
                await tts_queue.put(response)

        except asyncio.CancelledError:
            logging.info("LLM worker cancelled.")
            break
        except Exception as e:
            logging.error(f"LLM worker error: {e}", exc_info=True) # exc_info provides a full traceback
            break

# async def tts_worker(tts_queue: asyncio.Queue, stop_event: asyncio.Event, ws: WebSocket):
#     """
#     Asynchronously gets text from the LLM worker, generates speech,
#     and sends the audio data back to the client via WebSocket.
#     """
#     logging.info("TTS worker started")
#     while True:
#         try:
#             text = await tts_queue.get()
#             if text is None:
#                 break

#             if stop_event.is_set():
#                 logging.info("TTS interrupted by user, skipping generation.")
#                 continue

#             logging.info(f"TTS generating for: {text}")
#             audio_buf = await asyncio.to_thread(text_to_speech, text)
#             await ws.send_bytes(audio_buf.getvalue())

#         except asyncio.CancelledError:
#             logging.info("TTS worker cancelled.")
#             break
#         except Exception as e:
#             logging.error(f"TTS worker error: {e}", exc_info=True)
#             break

async def tts_worker(tts_queue: asyncio.Queue, stop_event: asyncio.Event, ws: WebSocket):
    """
    Asynchronously gets text from the LLM worker, generates speech,
    and sends the audio data back to the client via WebSocket.
    """
    logging.info("TTS worker started")
    while True:
        try:
            text = await tts_queue.get()
            if text is None:
                break

            if stop_event.is_set():
                logging.info("TTS interrupted by user, skipping generation.")
                continue

            logging.info(f"TTS generating for: {text}")

            # --- UPDATED LOGIC ---
            # 1. Get the TTS API key
            api_key = get_tts_api_key()

            # 2. Call the new buffer-based TTS function
            # NOTE: We assume 'text_to_speech_buffer' is an async function
            audio_buf = await text_to_speech_buffer(
                Config.TTS_MODEL,
                api_key,
                text,
                Config.LOCAL_MODEL_PATH,
                None
            )
            
            # 3. Send the resulting audio bytes to the client
            # (Assuming audio_buf has a .getvalue() method like a BytesIO object)
            if audio_buf:
                await ws.send_bytes(audio_buf.getvalue())
            # --- END UPDATED LOGIC ---

        except asyncio.CancelledError:
            logging.info("TTS worker cancelled.")
            break
        except Exception as e:
            logging.error(f"TTS worker error: {e}", exc_info=True)
            break

# --- WebSocket route ---
@app.websocket("/ws/audio")
async def audio_ws(ws: WebSocket):
    await ws.accept()
    logging.info("Client connected")

    # --- Create per-connection state ---
    llm_queue = asyncio.Queue()
    tts_queue = asyncio.Queue()
    stop_event = asyncio.Event()
    chat_history = []  # <-- Create a chat history for this specific connection

    # Create and start the worker tasks for this specific client
    llm_task = asyncio.create_task(llm_worker(llm_queue, tts_queue, ws, chat_history))
    tts_task = asyncio.create_task(tts_worker(tts_queue, stop_event, ws))

    # VAD state variables
    vad_buffer = deque(maxlen=8)
    pre_buffer = deque(maxlen=PRE_BUFFER_SIZE)
    speech_buffer = []
    speech_active = False
    trailing_silence = 0

    try:
        while True:
            chunk_bytes = await ws.receive_bytes()
            pcm_f32 = int16_bytes_to_float32(chunk_bytes)

            offset = 0
            while offset + CHUNK_SIZE <= len(pcm_f32):
                frame = pcm_f32[offset : offset + CHUNK_SIZE]
                offset += CHUNK_SIZE
                pre_buffer.extend(frame)

                with torch.no_grad():
                    t = torch.from_numpy(frame).float().unsqueeze(0)
                    prob = vad_model(t, SAMPLE_RATE).item()

                is_speech = prob > VAD_THRESHOLD
                vad_buffer.append(is_speech)
                recent = list(vad_buffer)[-CONSECUTIVE_SPEECH:]
                consecutive = sum(1 for v in recent if v)

                if not speech_active:
                    if consecutive >= CONSECUTIVE_SPEECH:
                        speech_active = True
                        trailing_silence = 0
                        if len(pre_buffer) > 0:
                            speech_buffer.append(np.array(pre_buffer, dtype=np.float32))
                        speech_buffer.append(frame.copy())
                        stop_event.set()
                        await ws.send_text("user speaking ...")
                        logging.info(">>> User started speaking")
                else: # speech_active is True
                    speech_buffer.append(frame.copy())
                    if is_speech:
                        trailing_silence = 0
                    else:
                        trailing_silence += 1
                        if trailing_silence >= SILENCE_TAIL_FRAMES:
                            audio = np.concatenate(speech_buffer) if speech_buffer else np.array([], dtype=np.float32)
                            speech_buffer.clear()
                            speech_active = False
                            trailing_silence = 0

                            await ws.send_text("user stop speaking ...")
                            logging.info("<<< User stopped speaking")

                            if audio.size > 0:
                                mp3_buf = float32_to_mp3_buffer(audio, SAMPLE_RATE)
                                transcription_api_key = get_transcription_api_key()
                               
                                text = await asyncio.to_thread(
                                    transcribe_audio_from_buffer,
                                    Config.TRANSCRIPTION_MODEL,
                                    transcription_api_key,
                                    mp3_buf,
                                    Config.LOCAL_MODEL_PATH,
                                    None,
                                )

                                if text and text.strip():
                                    await ws.send_text(f"transcript: {text}")
                                    stop_event.clear()
                                    await llm_queue.put(text)
   
    except Exception as e:
        logging.info(f"WebSocket closed with exception: {e}")

    finally:
        logging.info("Client disconnected. Cleaning up tasks...")
        await llm_queue.put(None)
        await tts_queue.put(None)
       
        llm_task.cancel()
        tts_task.cancel()
        await asyncio.gather(llm_task, tts_task, return_exceptions=True)
        logging.info("Cleanup complete.")

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8888)
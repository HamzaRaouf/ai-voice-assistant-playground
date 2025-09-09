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
import json
import uuid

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

# --- NEW: More robust VAD timing constants ---
PAUSE_THRESHOLD_SECONDS = 2.0  # Allow up to a 2-second pause (like for breathing)
MAX_SPEECH_SECONDS = 30.0      # Max duration of a single user utterance

# Calculate frame-based limits from seconds
FRAMES_PER_SECOND = SAMPLE_RATE / CHUNK_SIZE
SILENCE_TAIL_FRAMES = int(PAUSE_THRESHOLD_SECONDS * FRAMES_PER_SECOND)
MAX_SPEECH_FRAMES = int(MAX_SPEECH_SECONDS * FRAMES_PER_SECOND)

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

def create_conversation_text_message(role: str, content: str) -> str:
    """Creates a JSON string for the ConversationText message type."""
    message = {
        "type": "ConversationText",
        "role": role,
        "content": content
    }
    return json.dumps(message)

def create_function_call_request(tool_calls: list) -> str:
    """Creates a JSON string for the FunctionCallRequest message type."""
    functions_to_call = []
    for tool_call in tool_calls:
        functions_to_call.append({
            "id": tool_call.id,  # The model provides an ID for the call
            "name": tool_call.function.name,
            "arguments": tool_call.function.arguments,
            "client_side": True  # Assuming tools from the client are client-side
        })

    message = {
        "type": "FunctionCallRequest",
        "functions": functions_to_call
    }
    return json.dumps(message)

# --- NEW: Helper functions for message handling ---

async def handle_text_message(text: str, ws: WebSocket, llm_queue: asyncio.Queue,
                            chat_history: list, connection_settings: dict):
    """Handle incoming text messages from client (e.g., FunctionCallResponse)"""
    try:
        message = json.loads(text)

        if message.get("type") == "FunctionCallResponse":
            logging.info(f"Received FunctionCallResponse: {message}")

            # Create a tool message for the chat history
            tool_message = {
                "role": "tool",
                "content": message.get("result", ""),
                "tool_call_id": message.get("id")
            }

            # Append the tool response to chat history
            chat_history.append(tool_message)

            # Trigger a new LLM call to process the tool response
            await llm_queue.put("__tool_response__")  # Special marker for tool responses

        else:
            logging.info(f"Received unknown text message: {text}")

    except json.JSONDecodeError:
        logging.info(f"Received non-JSON text message: {text}")
    except Exception as e:
        logging.error(f"Error handling text message: {e}")

async def handle_audio_chunk(chunk_bytes: bytes, ws: WebSocket, llm_queue: asyncio.Queue, stop_event: asyncio.Event,
                           vad_buffer, pre_buffer, speech_buffer, speech_active, silent_frames_after_speech, speech_frames_count):
    """Handle incoming audio chunks (extracted from the main loop)"""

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

        if not speech_active[0]:
            if consecutive >= CONSECUTIVE_SPEECH:
                speech_active[0] = True
                silent_frames_after_speech[0] = 0
                speech_frames_count[0] = 0  # Reset max speech counter
                if len(pre_buffer) > 0:
                    speech_buffer.append(np.array(pre_buffer, dtype=np.float32))
                speech_buffer.append(frame.copy())
                stop_event.set()
                await ws.send_text("user speaking ...")
                logging.info(">>> User started speaking")
        else:  # speech_active is True
            speech_buffer.append(frame.copy())
            speech_frames_count[0] += 1  # Increment speech frame counter

            if is_speech:
                silent_frames_after_speech[0] = 0
            else:
                silent_frames_after_speech[0] += 1

            # Check for end of speech using new constants
            end_of_speech = False
            if silent_frames_after_speech[0] >= SILENCE_TAIL_FRAMES:
                logging.info("<<< User stopped speaking (silence timeout)")
                end_of_speech = True

            if speech_frames_count[0] >= MAX_SPEECH_FRAMES:
                logging.info("<<< User stopped speaking (max duration reached)")
                end_of_speech = True

            if end_of_speech:
                audio = np.concatenate(speech_buffer) if speech_buffer else np.array([], dtype=np.float32)
                speech_buffer.clear()
                speech_active[0] = False
                silent_frames_after_speech[0] = 0
                speech_frames_count[0] = 0

                await ws.send_text("user stop speaking ...")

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
                        await ws.send_text(create_conversation_text_message(role="user", content=text))
                        stop_event.clear()
                        await llm_queue.put(text)


# --- Worker Tasks ---

# async def llm_worker(
#     llm_queue: asyncio.Queue,
#     tts_queue: asyncio.Queue,
#     ws: WebSocket,
#     chat_history: list, #  Pass the history list to the worker
#     connection_settings: dict
# ):
#     """
#     Asynchronously gets transcribed text, generates a response from the LLM,
#     sends the text response back to the client, and queues the text for TTS.
#     """
#     logging.info("LLM worker started")
#     while True:
#         try:
#             text = await llm_queue.get()
#             if text is None:
#                 break

#             logging.info(f"LLM input: {text}")

#             # 1. Append the user's message to the chat history
#             chat_history.append({"role": "user", "content": text})

#             # 2. Get the necessary API key
#             response_api_key = get_response_api_key()
#             tools = connection_settings.get('tools_list', [])

#             # 3. Call generate_response with all required arguments
#             response = await asyncio.to_thread(
#                 generate_response,
#                 Config.RESPONSE_MODEL,
#                 response_api_key,
#                 chat_history,
#                 Config.LOCAL_MODEL_PATH,
#                 tools=tools
#             )

#             if response:
#                 logging.info(f"LLM output: {response}")
#                 # 4. Append the assistant's response to maintain context for the next turn
#                 chat_history.append({"role": "assistant", "content": response})

#                 # 5. Manage chat history length (keep system prompt + max_history_length - 1 recent messages)
#                 max_length = connection_settings.get('max_history_length', 7)
#                 if len(chat_history) > max_length:
#                     # Keep system prompt (first message) and the most recent messages
#                     chat_history[:] = [chat_history[0]] + chat_history[-(max_length-1):]

#                 # await ws.send_text(f"llm_response: {response}")
#                 await ws.send_text(create_conversation_text_message(role="assistant", content=response))
#                 await tts_queue.put(response)

#         except asyncio.CancelledError:
#             logging.info("LLM worker cancelled.")
#             break
#         except Exception as e:
#             logging.error(f"LLM worker error: {e}", exc_info=True) # exc_info provides a full traceback
#             break

# In your server.py file

async def llm_worker(
    llm_queue: asyncio.Queue,
    tts_queue: asyncio.Queue,
    ws: WebSocket,
    chat_history: list,
    connection_settings: dict
):
    logging.info("LLM worker started")
    while True:
        try:
            text = await llm_queue.get()
            if text is None: break

            # Handle special marker for tool response processing
            if text == "__tool_response__":
                logging.info("Processing tool response - continuing LLM call")
                # Don't append this marker to chat history, just continue with existing history
                response_api_key = get_response_api_key()
                tools = connection_settings.get('tools_list', [])

                response_message = await asyncio.to_thread(
                    generate_response,
                    Config.RESPONSE_MODEL,
                    response_api_key,
                    chat_history,
                    Config.LOCAL_MODEL_PATH,
                    None, # cancellation_event
                    tools=tools
                )

                # After tool response processing, we should always get a text response
                if response_message and response_message.content:
                    response_text = response_message.content
                    logging.info(f"LLM output after tool call: {response_text}")

                    # Append the assistant's response to history
                    chat_history.append({"role": "assistant", "content": response_text})

                    # Manage chat history length
                    max_length = connection_settings.get('max_history_length', 7)
                    if len(chat_history) > max_length:
                        chat_history[:] = [chat_history[0]] + chat_history[-(max_length-1):]

                    # Send ConversationText and queue for TTS
                    await ws.send_text(create_conversation_text_message(role="assistant", content=response_text))
                    await tts_queue.put(response_text)

            else:
                # Normal user input processing
                logging.info(f"LLM input: {text}")
                chat_history.append({"role": "user", "content": text})

                response_api_key = get_response_api_key()

                # --- ✅ NEW: GET TOOLS FROM SETTINGS ---
                tools = connection_settings.get('tools_list', [])

                # --- ✅ MODIFIED: CALL WITH TOOLS ---
                response_message = await asyncio.to_thread(
                    generate_response,
                    Config.RESPONSE_MODEL,
                    response_api_key,
                    chat_history,
                    Config.LOCAL_MODEL_PATH,
                    None, # cancellation_event
                    tools=tools # Pass the tools here
                )

                # --- ✅ NEW: HANDLE DIFFERENT RESPONSE TYPES ---
                if response_message:
                    # Case 1: The model wants to call a function
                    if response_message.tool_calls:
                        logging.info(f"LLM requested a function call: {response_message.tool_calls}")
                        # Append the tool call request to history for context
                        chat_history.append(response_message)

                        # Send the FunctionCallRequest to the client
                        function_call_payload = create_function_call_request(response_message.tool_calls)
                        await ws.send_text(function_call_payload)

                        # IMPORTANT: Do NOT proceed to TTS when tool calls are requested
                        # The flow will continue when client sends FunctionCallResponse

                    # Case 2: The model returned a regular text response
                    elif response_message.content:
                        response_text = response_message.content
                        logging.info(f"LLM output: {response_text}")

                        # Append the assistant's response to history
                        chat_history.append({"role": "assistant", "content": response_text})

                        # Manage chat history length (as before)
                        max_length = connection_settings.get('max_history_length', 7)
                        if len(chat_history) > max_length:
                            chat_history[:] = [chat_history[0]] + chat_history[-(max_length-1):]

                        # Send ConversationText and queue for TTS (as before)
                        await ws.send_text(create_conversation_text_message(role="assistant", content=response_text))
                        await tts_queue.put(response_text)

        except asyncio.CancelledError:
            logging.info("LLM worker cancelled.")
            break
        except Exception as e:
            logging.error(f"LLM worker error: {e}", exc_info=True)
            break
async def tts_worker(tts_queue: asyncio.Queue, stop_event: asyncio.Event, ws: WebSocket, connection_settings: dict):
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
                None,
                connection_settings.get('speaker_voice', 'af_jessica')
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

    # --- Wait for initial settings ---
    try:
        settings_data = await ws.receive_text()
        settings = eval(settings_data)  # Parse the settings JSON-like string
        logging.info(f"Received settings: {settings}")

        # Extract settings with defaults
        system_prompt = settings.get('system_prompt') or 'You are a helpful assistant answer the user\'s question with politically correct answers, you answer should be concise and short, maximum 3 lines. Please provide a clean response with no special characters like \'*\', \'#\', etc. Just give me the plain text and answer in the same language as the user\'s question'
        speaker_voice = settings.get('speaker_voice') or 'af_jessica'
        tools_list = settings.get('tools_list') or []
        max_history_length = settings.get('max_history_length') or 7  # Default to 7
    except Exception as e:
        logging.error(f"Failed to receive settings: {e}")
        # Use defaults if settings not received
        system_prompt = 'You are a helpful assistant.'
        speaker_voice = 'default'
        tools_list = []
        max_history_length = 7

    # --- Create per-connection state ---
    llm_queue = asyncio.Queue()
    tts_queue = asyncio.Queue()
    stop_event = asyncio.Event()

    # Initialize chat history with system prompt
    chat_history = [{"role": "system", "content": system_prompt}]

    # Store settings for use in workers
    connection_settings = {
        'speaker_voice': speaker_voice,
        'tools_list': tools_list,
        'max_history_length': max_history_length
    }

    # Create and start the worker tasks for this specific client
    llm_task = asyncio.create_task(llm_worker(llm_queue, tts_queue, ws, chat_history, connection_settings))
    tts_task = asyncio.create_task(tts_worker(tts_queue, stop_event, ws, connection_settings))


    # VAD state variables (moved from global to local)
    vad_buffer = deque(maxlen=8)
    pre_buffer = deque(maxlen=PRE_BUFFER_SIZE)
    speech_buffer = []
    speech_active = [False]  # Use list to make it mutable in nested function
    silent_frames_after_speech = [0]
    speech_frames_count = [0]

    try:
        while True:
            # Handle both text messages (for FunctionCallResponse) and binary messages (audio)
            message = await ws.receive()

            if message["type"] == "websocket.receive":
                if "text" in message:
                    # Handle text messages (FunctionCallResponse, etc.)
                    await handle_text_message(message["text"], ws, llm_queue, chat_history, connection_settings)
                elif "bytes" in message:
                    # Handle audio bytes
                    chunk_bytes = message["bytes"]
                    await handle_audio_chunk(chunk_bytes, ws, llm_queue, stop_event,
                                           vad_buffer, pre_buffer, speech_buffer, speech_active,
                                           silent_frames_after_speech, speech_frames_count)

            # Keep processing audio chunks if available
            # Note: This maintains backward compatibility with the existing audio processing
   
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
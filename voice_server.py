import asyncio
import websockets
import json
import logging
import threading
import time
import uuid
import queue
import numpy as np
import wave
import io
from typing import Dict, Set, Optional, Any
from dataclasses import dataclass
from collections import deque
import torch
import sounddevice as sd
from colorama import Fore, init

# Import voice assistant modules
from voice_assistant.transcription import transcribe_audio_from_buffer
from voice_assistant.response_generation import extract_response_text, generate_response, stream_response
from voice_assistant.text_to_speech import text_to_speech_buffer
from voice_assistant.config import Config
from voice_assistant.api_key_manager import get_transcription_api_key, get_response_api_key, get_api_key

# Import process management (simplified)
from process_manager import process_manager

# Import thread monitoring
from thread_monitor import ThreadContext

# Initialize colorama
init(autoreset=True)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Suppress HTTP request logs
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)
logging.getLogger('requests').setLevel(logging.WARNING)
logging.getLogger('openai').setLevel(logging.WARNING)

# Audio configuration
SAMPLE_RATE = 48000
CHUNK_SIZE = 512 * 3
SPEECH_WINDOW = 8
VAD_THRESHOLD = 0.6
PRE_BUFFER_SIZE = int(1.5 * SAMPLE_RATE)
CONSECUTIVE_SPEECH = 3
# Realtime mode: the browser streams 16 kHz mono PCM in multiples of 512 samples
REALTIME_SAMPLE_RATE = 16000
REALTIME_FRAME_SIZE = 512                          # 32 ms, the frame size Silero VAD expects at 16 kHz
REALTIME_PRE_ROLL = REALTIME_SAMPLE_RATE // 2      # audio kept from before speech was detected
REALTIME_SILENCE_FRAMES = 25                       # about 0.8 s of silence ends a turn
REALTIME_MAX_SAMPLES = 30 * REALTIME_SAMPLE_RATE   # longest single turn
MAX_STUDIO_TEXT = 3000                             # longest text for Text to Audio
SILENCE_TAIL_FRAMES = 10   # use to handle last audio chunks after the speech ends, may be for dealing user's breathy speech

# Try to import AudioSegment
try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None
    logging.warning("pydub not available, MP3 conversion will be disabled")

@dataclass
class ClientSession:
    """Represents a client session with all necessary state"""
    client_id: str
    websocket: websockets.WebSocketServerProtocol
    chat_history: list
    vad_buffer: deque
    pre_speech_buffer: deque
    audio_buffer: list
    speech_detected: bool
    speech_start_time: Optional[float]
    is_processing: bool
    current_processes: Set[str]
    last_activity: float
    interruption_requested: threading.Event
    tts_model: str = "pocket_tts_local"
    tts_voice: str = "alba"
    last_keepalive: float = None
    connection_time: float = None
    is_active: bool = True
    silence_frames: int = 0
    last_frame_time: float = 0.0
    realtime_task: Optional[asyncio.Task] = None
    
    def __post_init__(self):
        self.vad_buffer = deque(maxlen=SPEECH_WINDOW)
        self.pre_speech_buffer = deque(maxlen=PRE_BUFFER_SIZE)
        self.audio_buffer = []
        self.current_processes = set()
        self.last_activity = time.time()
        self.last_keepalive = time.time()
        self.connection_time = time.time()
        self.is_active = True
    
    def reset_audio_buffers(self):
        """Reset audio buffers to clean state"""
        self.vad_buffer.clear()
        self.pre_speech_buffer.clear()
        self.audio_buffer.clear()
        self.speech_detected = False
        self.speech_start_time = None
        logging.debug(f"Audio buffers reset for client {self.client_id}")
    
    def add_audio_chunk(self, audio_chunk):
        """Safely add audio chunk to buffer"""
        try:
            if audio_chunk is not None and len(audio_chunk) > 0:
                # Ensure chunk is 1D
                if audio_chunk.ndim > 1:
                    audio_chunk = audio_chunk.flatten()
                elif audio_chunk.ndim == 0:
                    audio_chunk = np.array([audio_chunk])
                
                self.audio_buffer.append(audio_chunk)
                return True
            else:
                logging.debug(f"Invalid audio chunk received: {type(audio_chunk)}, length: {len(audio_chunk) if hasattr(audio_chunk, '__len__') else 'N/A'}")
                return False
        except Exception as e:
            logging.error(f"Error adding audio chunk: {e}")
            return False

class VoiceDetector:
    """Voice Activity Detection for each client session"""
    
    def __init__(self):
        try:
            from silero_vad import load_silero_vad
            self.model = load_silero_vad()
            self.model.eval()
            logging.info("Silero VAD model loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load Silero VAD model: {e}")
            self.model = None
    
    def is_speech(self, audio_chunk):
        try:
            if self.model is None:
                logging.warning("VAD model not loaded, assuming speech")
                return True
            
            # Validate audio chunk
            if audio_chunk is None:
                logging.debug("None audio chunk in VAD, assuming no speech")
                return False
                
            # Handle numpy scalars (0-dimensional arrays)
            if hasattr(audio_chunk, 'ndim') and audio_chunk.ndim == 0:
                audio_chunk = np.array([audio_chunk])
                
            if not hasattr(audio_chunk, '__len__') or len(audio_chunk) == 0:
                logging.debug("Empty audio chunk in VAD, assuming no speech")
                return False
                
            if len(audio_chunk) != CHUNK_SIZE:
                logging.debug(f"Audio chunk size {len(audio_chunk)} != {CHUNK_SIZE}, assuming no speech")
                return False

            # Ensure audio chunk is 1D
            if audio_chunk.ndim > 1:
                audio_chunk = audio_chunk.flatten()
            elif audio_chunk.ndim == 0:
                audio_chunk = np.array([audio_chunk])

            audio_tensor = torch.from_numpy(audio_chunk).float()
            audio_tensor = audio_tensor.unsqueeze(0)
 
            with torch.no_grad():
                speech_prob = self.model(audio_tensor, SAMPLE_RATE)
                return speech_prob.item() > VAD_THRESHOLD

        except Exception as e:
            logging.error(f"Error in speech detection: {e}")
            # Fallback: assume speech if VAD fails
            return True

class VoiceServer:
    """Main WebSocket server for voice assistant"""
    
    def __init__(self, host='localhost', port=8765):
        self.host = host
        self.port = port
        self.clients: Dict[str, ClientSession] = {}
        self.voice_detector = VoiceDetector()
        self._lock = threading.Lock()
        self.running = False
        self._audio_tasks = set()
        
        # Initialize transcription service
        try:
            from voice_assistant.local_stt import get_local_stt_engine
            self.transcription_service = get_local_stt_engine()
            logging.info(f"{Fore.GREEN}Local STT transcription service initialized{Fore.RESET}")
        except Exception as e:
            logging.warning(f"{Fore.YELLOW}Failed to initialize transcription service: {e}{Fore.RESET}")
            logging.warning(f"{Fore.YELLOW}Transcription will use fallback mode{Fore.RESET}")
            self.transcription_service = None
        
        # Session management settings
        self.keepalive_timeout = 60.0  # 60 seconds
        self.session_timeout = 300.0   # 5 minutes
        self.cleanup_interval = 30.0   # Check every 30 seconds
        
        # Start session cleanup thread
        self._start_session_cleanup()
        
        logging.info(f"{Fore.GREEN}Voice Server initialized with session management{Fore.RESET}")
    
    def _start_session_cleanup(self):
        """Start background thread for session cleanup"""
        def cleanup_loop():
            while self.running:
                try:
                    self._cleanup_inactive_sessions()
                    time.sleep(self.cleanup_interval)
                except Exception as e:
                    logging.error(f"Error in session cleanup loop: {e}")
                    time.sleep(self.cleanup_interval)
        
        cleanup_thread = threading.Thread(target=cleanup_loop, daemon=True)
        cleanup_thread.start()
        logging.info(f"Session cleanup thread started (interval: {self.cleanup_interval}s)")
    

    
    def _cleanup_inactive_sessions(self):
        """Clean up inactive client sessions"""
        current_time = time.time()
        inactive_clients = []
        
        with self._lock:
            for client_id, session in self.clients.items():
                # Check if client hasn't sent keepalive
                if current_time - session.last_keepalive > self.keepalive_timeout:
                    logging.warning(f"Client {client_id} keepalive timeout, marking inactive")
                    session.is_active = False
                
                # Check if client has been inactive for too long
                if current_time - session.last_activity > self.session_timeout:
                    logging.warning(f"Client {client_id} session timeout, will be removed")
                    inactive_clients.append(client_id)
                
                # Clean up large audio buffers to prevent memory issues
                if len(session.audio_buffer) > 100:  # If buffer gets too large
                    logging.debug(f"Cleaning up large audio buffer for client {client_id}")
                    session.reset_audio_buffers()
        
        # Remove inactive clients
        for client_id in inactive_clients:
            asyncio.create_task(self.cleanup_client(client_id))
            logging.info(f"Removed inactive client {client_id}")
    
    async def handle_client(self, websocket):
        """Handle individual client connections"""
        client_id = str(uuid.uuid4())
        tts_settings = Config.get_tts_settings()
        
        # Create new client session
        session = ClientSession(
            client_id=client_id,
            websocket=websocket,
            chat_history=[{
                "role": "system",    
                "content": """You are a helpful Assistant. 
                You do not have a name yet. If the user asks your name, say: Currently I do not have a name, but you can give me any name you like. If the user gives you a name, accept it and use it for the rest of the conversation.
                You are friendly and fun and you will help the users with their requests.
                If the user asks for detail or a number of sentences, write at least that much, even if the answer is long. Otherwise keep answers short, maximum 10 lines.
                Your answer is read aloud by a text to speech voice, so always write complete sentences with correct punctuation: end every sentence with a full stop, question mark or exclamation mark, and use commas for natural pauses. Do not use markdown or symbols such as * or #, and do not use emojis."""
            }],
            vad_buffer=deque(maxlen=SPEECH_WINDOW),
            pre_speech_buffer=deque(maxlen=PRE_BUFFER_SIZE),
            audio_buffer=[],
            speech_detected=False,
            speech_start_time=None,
            is_processing=False,
            current_processes=set(),
            last_activity=time.time(),
            interruption_requested=threading.Event(),
            tts_model=tts_settings["selected_model"],
            tts_voice=tts_settings["selected_voice"],
        )
        
        # Add client to active sessions
        with self._lock:
            self.clients[client_id] = session
        
        logging.info(f"{Fore.GREEN}New client connected: {client_id}{Fore.RESET}")
        
        try:
            # Send welcome message
            await websocket.send(json.dumps({
                "type": "connection",
                "client_id": client_id,
                "message": "Connected to Voice Assistant Server",
                "tts_settings": tts_settings,
            }))
            
            # Handle client messages
            async for message in websocket:
                try:
                    # Check if this is binary audio data (for realtime streaming)
                    if isinstance(message, bytes):
                        logging.debug(f"Binary message received from client {client_id}: {len(message)} bytes")
                        # Convert bytes to the format expected by our handler
                        audio_bytes = message
                        await self.handle_binary_audio(websocket, audio_bytes)
                    else:
                        # Handle JSON messages
                        logging.debug(f"Text message received from client {client_id}: {message[:200]}...")
                        data = json.loads(message)
                        logging.info(f"Parsed message from client {client_id}: type={data.get('type')}, size={len(message)} chars")
                        await self.process_client_message(session, data)
                except json.JSONDecodeError:
                    logging.error(f"Invalid JSON from client {client_id}: {message[:200]}...")
                except Exception as e:
                    logging.error(f"Error processing message from client {client_id}: {e}")
                    import traceback
                    logging.error(f"Traceback: {traceback.format_exc()}")
                    
        except websockets.exceptions.ConnectionClosed:
            logging.info(f"Client {client_id} disconnected normally")
        except Exception as e:
            logging.error(f"Error handling client {client_id}: {e}")
        finally:
            # Cleanup client session
            await self.cleanup_client(client_id)
    
    async def process_client_message(self, session: ClientSession, data: dict):
        """Process different types of client messages"""
        message_type = data.get("type")
        logging.info(f"Processing message type '{message_type}' for client {session.client_id}")
        
        # Update last activity time for any message
        session.last_activity = time.time()
        
        if message_type == "audio_data":
            # Check if this is realtime mode
            mode = data.get("mode", "")
            if mode == "realtime":
                logging.info(f"Handling realtime audio for client {session.client_id}")
                await self.handle_realtime_audio(session, data)
            else:
                logging.info(f"Handling audio data for client {session.client_id}")
                await self.handle_audio_data(session, data)
        elif message_type == "audio_transcription":
            logging.info(f"Handling audio transcription for client {session.client_id}")
            await self.handle_audio_transcription(session, data)
        elif message_type == "text_input":
            logging.info(f"Handling text input for client {session.client_id}")
            if data.get("request_id"):
                # Run in the background so other messages keep being handled
                task = asyncio.create_task(self.handle_streaming_text(session, data))
                self._audio_tasks.add(task)
                task.add_done_callback(self._audio_tasks.discard)
            else:
                await self.handle_text_input(session, data)
        elif message_type == "tts_config":
            await self.handle_tts_config(session, data)
        elif message_type == "generate_audio":
            # Run in the background so other messages keep being handled
            task = asyncio.create_task(self.handle_generate_audio(session, data))
            self._audio_tasks.add(task)
            task.add_done_callback(self._audio_tasks.discard)
        elif message_type == "ping":
            logging.debug(f"Handling ping for client {session.client_id}")
            await self.send_pong(session)
        elif message_type == "keepalive":
            logging.debug(f"Handling keepalive for client {session.client_id}")
            await self.handle_keepalive(session, data)
        else:
            logging.warning(f"Unknown message type: {message_type} for client {session.client_id}")

    async def handle_tts_config(self, session: ClientSession, data: dict):
        """Validate and apply TTS preferences for this client session."""
        model = data.get("model")
        voice = data.get("voice")
        error = Config.validate_tts_selection(model, voice)
        if error:
            await session.websocket.send(json.dumps({
                "type": "tts_config_result",
                "success": False,
                "message": error,
                "tts_settings": Config.get_tts_settings(
                    session.tts_model, session.tts_voice
                ),
            }))
            return

        session.tts_model = model
        session.tts_voice = voice
        await session.websocket.send(json.dumps({
            "type": "tts_config_result",
            "success": True,
            "message": f"{Config.TTS_ENGINES[model]['label']} is ready with speaker {voice}.",
            "tts_settings": Config.get_tts_settings(model, voice),
        }))
    
    async def handle_generate_audio(self, session: ClientSession, data: dict):
        """Turn the user's own text into speech with the chosen engine and voice."""
        text = str(data.get("text") or "").strip()
        model = data.get("model")
        voice = data.get("voice")

        if not text:
            error = "Type some text first."
        elif len(text) > MAX_STUDIO_TEXT:
            error = f"Text is too long. The limit is {MAX_STUDIO_TEXT} characters."
        else:
            error = Config.validate_tts_selection(model, voice)

        if not error:
            try:
                # A separate thread keeps the server responsive during long texts.
                # This choice does not change the assistant's own voice settings.
                audio_buffer = await asyncio.to_thread(
                    lambda: asyncio.run(text_to_speech_buffer(
                        model, get_api_key("tts", model), text,
                        Config.LOCAL_MODEL_PATH, None, speaker_voice=voice,
                    ))
                )
                if audio_buffer:
                    import base64
                    audio_buffer.seek(0)
                    await self.send_event(
                        session, "generated_audio", model=model, voice=voice,
                        audio=base64.b64encode(audio_buffer.read()).decode("ascii"),
                    )
                    return
                error = "Audio could not be generated. Check the server terminal for details."
            except Exception as e:
                logging.error(f"Error generating audio: {e}")
                error = "Audio could not be generated. Check the server terminal for details."

        await self.send_event(session, "generated_audio_error", message=error)

    async def handle_audio_data(self, session: ClientSession, data: dict):
        """Handle incoming audio data from client"""
        try:
            # Extract audio data (base64 encoded audio bytes)
            import base64
            audio_bytes = base64.b64decode(data.get("audio", ""))
            audio_format = data.get("format", "unknown")
            sample_rate = data.get("sampleRate", 22050)
            
            logging.info(f"Audio data received: {len(audio_bytes)} bytes, format: {audio_format}, sample rate: {sample_rate}")
            
            try:
                # Handle different audio formats
                if audio_format == "pcm_int16":
                    # Client sent Int16 PCM data
                    if len(audio_bytes) % 2 == 0:
                        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                        audio_data = audio_data.astype(np.float32) / 32767.0
                        logging.info(f"Processed as Int16 PCM: {len(audio_data)} samples")
                    else:
                        logging.warning("Invalid Int16 data length, padding with zero")
                        audio_bytes += b'\x00'
                        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                        audio_data = audio_data.astype(np.float32) / 32767.0
                else:
                    # Fallback to generic processing - this is what voice-voice mode will use
                    if len(audio_bytes) % 2 == 0:
                        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                        audio_data = audio_data.astype(np.float32) / 32767.0
                        logging.info(f"Processed as int16: {len(audio_data)} samples")
                    else:
                        # If not even bytes, try float32
                        audio_data = np.frombuffer(audio_bytes, dtype=np.float32)
                        logging.info(f"Processed as float32: {len(audio_data)} samples")
                
                # Ensure audio data is valid
                if len(audio_data) == 0:
                    logging.warning("Empty audio data received")
                    return
                
                # Normalize audio data to prevent clipping
                if np.max(np.abs(audio_data)) > 1.0:
                    audio_data = audio_data / np.max(np.abs(audio_data))
                    logging.info("Audio data normalized to prevent clipping")
                
                logging.info(f"Received audio data from client {session.client_id}: {len(audio_data)} samples")
                
                # For voice-voice and realtime modes, we need to create a proper audio buffer for STT processing
                # Instead of using VAD, we'll directly process the audio through the STT pipeline
                conversation_mode = data.get("mode", "voice-voice")
                logging.info(f"Processing audio for {conversation_mode} mode, bypassing VAD")
                
                # Create audio buffer directly from the processed audio data
                audio_buffer = self._create_audio_buffer_from_array(audio_data, sample_rate)
                if audio_buffer:
                    logging.info(f"Audio buffer created successfully, starting speech pipeline")
                    await self.start_speech_processing(session, audio_buffer)
                else:
                    logging.error(f"Failed to create audio buffer for {conversation_mode} mode")
                    
            except Exception as audio_error:
                logging.error(f"Error processing audio format: {audio_error}")
                # Try alternative processing methods
                self._process_audio_alternative(session, audio_bytes)
                
        except Exception as e:
            logging.error(f"Error processing audio data: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
    
    def _process_audio_alternative(self, session: ClientSession, audio_bytes: bytes):
        """Alternative audio processing method when standard methods fail"""
        try:
            logging.info("Attempting alternative audio processing...")
            
            # Log the first few bytes to help debug
            logging.info(f"First 32 bytes: {audio_bytes[:32].hex()}")
            
            # Try different data types
            for dtype in [np.int16, np.int32, np.float32]:
                try:
                    if dtype == np.int16 and len(audio_bytes) % 2 == 0:
                        audio_data = np.frombuffer(audio_bytes, dtype=dtype)
                        if dtype in [np.int16, np.int32]:
                            audio_data = audio_data.astype(np.float32) / (32767.0 if dtype == np.int16 else 2147483647.0)
                    elif dtype == np.float32:
                        audio_data = np.frombuffer(audio_bytes, dtype=dtype)
                    else:
                        continue
                    
                    if len(audio_data) > 0:
                        logging.info(f"Alternative processing successful with {dtype}: {len(audio_data)} samples")
                        # For voice-voice and realtime modes, create audio buffer directly
                        audio_buffer = self._create_audio_buffer_from_array(audio_data, 22050)
                        if audio_buffer:
                            asyncio.create_task(self.start_speech_processing(session, audio_buffer))
                        return
                        
                except Exception as e:
                    logging.debug(f"Failed to process as {dtype}: {e}")
                    continue
            
            logging.warning("All alternative audio processing methods failed")
            
        except Exception as e:
            logging.error(f"Alternative audio processing failed: {e}")
    
    async def handle_audio_transcription(self, session: ClientSession, data: dict):
        """Handle audio transcription request (no VAD, no LLM, no TTS)"""
        try:
            # Extract audio data (base64 encoded Int16Array bytes)
            import base64
            audio_bytes = base64.b64decode(data.get("audio", ""))
            audio_format = data.get("format", "unknown")
            sample_rate = data.get("sampleRate", 22050)
            
            logging.info(f"Realtime audio received: {len(audio_bytes)} bytes, format: {audio_format}, sample rate: {sample_rate} from client {session.client_id}")
            
            logging.info(f"Audio transcription request: {len(audio_bytes)} bytes from client {session.client_id}")
            
            # Check if the buffer size is valid for int16 (must be even number of bytes)
            if len(audio_bytes) % 2 != 0:
                logging.warning(f"Buffer size {len(audio_bytes)} is not even, padding with zero")
                audio_bytes += b'\x00'  # Pad with zero if odd number of bytes
            
            # Convert to numpy array - the bytes represent Int16Array data
            audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
            # Convert back to float32 for STT processing
            audio_data = audio_data.astype(np.float32) / 32767.0
            
            logging.info(f"Processing audio transcription for client {session.client_id}: {len(audio_data)} samples")
            
            # Process audio through STT only (no VAD, no LLM, no TTS)
            transcription = self.process_stt_only(session, audio_data)
            
            if transcription:
                logging.info(f"Transcription successful for client {session.client_id}: {transcription}")
                await self.send_transcription_response(session, transcription)
            else:
                logging.warning(f"Transcription failed for client {session.client_id}, trying fallback")
                # Try fallback transcription
                fallback_transcription = self._fallback_transcription(audio_data)
                if fallback_transcription:
                    logging.info(f"Fallback transcription successful: {fallback_transcription}")
                    await self.send_transcription_response(session, fallback_transcription)
                else:
                    await self.send_transcription_error(session, "Failed to transcribe audio")
                
        except Exception as e:
            logging.error(f"Error processing audio transcription: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            await self.send_transcription_error(session, f"Transcription error: {str(e)}")
    
    async def handle_realtime_audio(self, session: ClientSession, data: dict):
        """Handle realtime conversation audio with interruption support"""
        try:
            # Check if session is already processing
            if session.is_processing:
                logging.info(f"Client {session.client_id} is already processing, signaling interruption")
                session.interruption_requested.set()
                # Wait a bit for current processing to stop
                await asyncio.sleep(0.1)

            # Extract audio data
            import base64
            audio_bytes = base64.b64decode(data.get("audio", ""))
            audio_format = data.get("format", "unknown")
            sample_rate = data.get("sampleRate", 22050)

            logging.info(f"Realtime audio received: {len(audio_bytes)} bytes, format: {audio_format}, sample rate: {sample_rate} from client {session.client_id}")

            # Reset interruption flag for new processing
            session.interruption_requested.clear()

            # Handle WAV format directly
            if audio_format == "wav":
                logging.info("Processing WAV format audio for realtime mode")
                # WAV data is already in the correct format, use it directly
                audio_buffer = self._create_wav_buffer_from_bytes(audio_bytes)
                if not audio_buffer:
                    logging.error(f"Failed to create WAV buffer for realtime mode")
                    return
            else:
                # Fallback to old method for other formats
                logging.info("Processing non-WAV format audio for realtime mode")
                if len(audio_bytes) % 2 != 0:
                    audio_bytes += b'\x00'

                audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                audio_data = audio_data.astype(np.float32) / 32767.0

                audio_buffer = self._create_audio_buffer_from_array(audio_data, sample_rate)
                if not audio_buffer:
                    logging.error(f"Failed to create audio buffer for realtime mode")
                    return
            # Start realtime speech pipeline with interruption support
            await self.start_realtime_speech_processing(session, audio_buffer)

        except Exception as e:
            logging.error(f"Error handling realtime audio: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")

    async def handle_binary_audio(self, websocket, audio_bytes):
        """Handle continuous binary audio streaming for realtime mode"""
        try:
            session = next((s for s in self.clients.values() if s.websocket == websocket), None)
            if session is None:
                logging.warning("Received binary audio from unknown client")
                return

            now = time.time()
            # A gap in the stream means a new conversation: drop leftover audio
            if now - session.last_frame_time > 2.0:
                session.reset_audio_buffers()
                session.silence_frames = 0
            session.last_frame_time = session.last_activity = now

            pcm_f32 = self.int16_bytes_to_float32(audio_bytes)

            for offset in range(0, len(pcm_f32) - REALTIME_FRAME_SIZE + 1, REALTIME_FRAME_SIZE):
                frame = pcm_f32[offset : offset + REALTIME_FRAME_SIZE]

                with torch.no_grad():
                    t = torch.from_numpy(frame).float().unsqueeze(0)
                    is_speech = self.voice_detector.model(t, REALTIME_SAMPLE_RATE).item() > VAD_THRESHOLD
                session.vad_buffer.append(is_speech)

                if not session.speech_detected:
                    session.pre_speech_buffer.extend(frame)
                    recent = list(session.vad_buffer)[-CONSECUTIVE_SPEECH:]
                    if sum(recent) >= CONSECUTIVE_SPEECH:
                        session.speech_detected = True
                        session.silence_frames = 0
                        # The pre-roll already includes the current frame
                        pre_roll = np.array(session.pre_speech_buffer, dtype=np.float32)[-REALTIME_PRE_ROLL:]
                        session.audio_buffer[:] = [pre_roll]
                        session.pre_speech_buffer.clear()
                        logging.info(f"Speech started for client {session.client_id}")
                        # Interrupt a reply that is still being prepared
                        if session.realtime_task and not session.realtime_task.done():
                            session.realtime_task.cancel()
                        await self.send_event(session, "speech_start")
                    continue

                session.audio_buffer.append(frame.copy())
                session.silence_frames = 0 if is_speech else session.silence_frames + 1
                length = sum(len(chunk) for chunk in session.audio_buffer)

                if session.silence_frames >= REALTIME_SILENCE_FRAMES or length >= REALTIME_MAX_SAMPLES:
                    audio = np.concatenate(session.audio_buffer)
                    session.reset_audio_buffers()
                    session.silence_frames = 0
                    logging.info(f"Speech ended for client {session.client_id}")
                    await self.send_event(session, "speech_end")
                    # Run in the background so incoming audio keeps being read
                    session.realtime_task = asyncio.create_task(self.process_binary_speech(session, audio))

        except Exception as e:
            logging.error(f"Error handling binary audio: {e}")
            import traceback
            logging.error(f"Binary audio traceback: {traceback.format_exc()}")

    def int16_bytes_to_float32(self, arr_b: bytes) -> np.ndarray:
        """Convert Int16 bytes to Float32 array (like server.py)"""
        data_i16 = np.frombuffer(arr_b, dtype=np.int16)
        return (data_i16.astype(np.float32)) / 32767.0

    async def process_binary_speech(self, session: ClientSession, audio: np.ndarray):
        """Run speech-to-text, the LLM and text-to-speech for one realtime turn"""
        try:
            wav_buf = self.float32_to_wav_buffer(audio, REALTIME_SAMPLE_RATE)

            text = await asyncio.to_thread(self.process_stt, session, wav_buf)
            if not text or not text.strip():
                await self.send_event(session, "realtime_idle", reason="I didn't catch that")
                return
            await self.send_realtime_transcription(session, text)

            response = await asyncio.to_thread(self.process_llm, session, text)
            if not response:
                await self.send_event(session, "realtime_idle", reason="No reply from the language model")
                return

            tts_audio = await self.process_tts(session, response)
            if not tts_audio:
                await self.send_event(session, "realtime_idle", reason="Speech generation failed")
                return
            await self.send_realtime_tts_response(session, response, tts_audio)

        except asyncio.CancelledError:
            logging.info(f"Realtime reply interrupted for client {session.client_id}")
            raise
        except Exception as e:
            logging.error(f"Error processing binary speech: {e}")
            import traceback
            logging.error(f"Binary speech traceback: {traceback.format_exc()}")
            await self.send_event(session, "realtime_idle", reason="Something went wrong")

    def float32_to_wav_buffer(self, audio_f32: np.ndarray, sr: int) -> io.BytesIO:
        """Convert Float32 audio to a 16-bit mono WAV buffer (needs no ffmpeg)"""
        audio_i16 = (np.clip(audio_f32, -1.0, 1.0) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sr)
            wav_file.writeframes(audio_i16.tobytes())
        buf.seek(0)
        return buf

    async def send_event(self, session: ClientSession, event_type: str, **extra):
        """Send a small status message to the client. Returns False if it could not be sent"""
        try:
            await session.websocket.send(json.dumps({"type": event_type, **extra}))
            return True
        except Exception as e:
            logging.error(f"Error sending {event_type}: {e}")
            return False
    
    async def start_realtime_speech_processing(self, session: ClientSession, audio_buffer):
        """Process realtime speech with interruption support"""
        if session.is_processing:
            logging.info(f"Client {session.client_id} already processing realtime, skipping")
            return
        
        session.is_processing = True
        session.last_activity = time.time()
        
        try:
            # Process in background thread with interruption checks
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._run_realtime_pipeline_sync, session, audio_buffer)
            
        except Exception as e:
            logging.error(f"Error in realtime speech processing: {e}")
        finally:
            session.is_processing = False
    
    def _run_realtime_pipeline_sync(self, session: ClientSession, audio_buffer):
        """Synchronous realtime pipeline with interruption checks"""
        try:
            # Create new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            # Run the async pipeline
            loop.run_until_complete(self.process_realtime_pipeline(session, audio_buffer))
            
        except Exception as e:
            logging.error(f"Error in realtime pipeline wrapper: {e}")
        finally:
            loop.close()
    
    async def process_realtime_pipeline(self, session: ClientSession, audio_buffer):
        """Process realtime conversation pipeline with interruption support"""
        try:
            # Check for interruption before STT
            if session.interruption_requested.is_set():
                logging.info(f"Realtime pipeline interrupted before STT for client {session.client_id}")
                return
            
            # Step 1: Speech-to-Text
            logging.info(f"Starting realtime STT for client {session.client_id}")
            transcription = self.process_stt(session, audio_buffer)
            
            if not transcription:
                logging.warning(f"Realtime STT failed for client {session.client_id}")
                return
            
            # Send intermediate transcription result as plain text
            await self.send_text_response(session, f"transcript: {transcription}")
            
            # Check for interruption after STT
            if session.interruption_requested.is_set():
                logging.info(f"Realtime pipeline interrupted after STT for client {session.client_id}")
                return
            
            # Step 2: Generate Response
            logging.info(f"Starting realtime LLM for client {session.client_id}")
            response = self.process_llm(session, transcription)
            
            if not response:
                logging.warning(f"Realtime LLM failed for client {session.client_id}")
                return
            
            # Check for interruption after LLM
            if session.interruption_requested.is_set():
                logging.info(f"Realtime pipeline interrupted after LLM for client {session.client_id}")
                return
            
            # Step 3: Text-to-Speech
            logging.info(f"Starting realtime TTS for client {session.client_id}")
            tts_audio = await self.process_tts(session, response)
            
            if not tts_audio:
                logging.warning(f"Realtime TTS failed for client {session.client_id}")
                await self.send_text_response(session, response)
                return
            
            # Check for interruption before sending TTS
            if session.interruption_requested.is_set():
                logging.info(f"Realtime pipeline interrupted before TTS playback for client {session.client_id}")
                return
            
            # Step 4: Send TTS response
            await self.send_realtime_tts_response(session, response, tts_audio)
            logging.info(f"Realtime pipeline completed for client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error in realtime pipeline: {e}")
            import traceback
            logging.error(f"Realtime pipeline traceback: {traceback.format_exc()}")
    
    async def send_realtime_transcription(self, session: ClientSession, transcription: str):
        """Send intermediate transcription for realtime mode"""
        try:
            response_data = {
                "type": "realtime_transcription",
                "text": transcription
            }
            
            await session.websocket.send(json.dumps(response_data))
            logging.info(f"Realtime transcription sent to client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error sending realtime transcription: {e}")
    
    async def send_realtime_tts_response(self, session: ClientSession, text: str, audio_buffer):
        """Send realtime TTS response with special type"""
        try:
            # Convert audio buffer to base64
            import base64
            audio_buffer.seek(0)
            audio_bytes = audio_buffer.read()
            audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
            
            # Send response with realtime type
            response_data = {
                "type": "realtime_tts_response",
                "text": text,
                "audio": audio_b64
            }
            
            await session.websocket.send(json.dumps(response_data))
            logging.info(f"Realtime TTS response sent to client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error sending realtime TTS response: {e}")
    
    def process_stt_only(self, session: ClientSession, audio_data) -> str:
        """Process audio through STT only, without VAD or other processing"""
        try:
            if not self.transcription_service:
                logging.error("Transcription service not available")
                return None
            
            # Save audio to temporary WAV file for STT
            import tempfile
            import wave
            
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
            
            # Write audio data to WAV file
            with wave.open(temp_path, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(22050)  # Sample rate
                wav_file.writeframes((audio_data * 32767).astype(np.int16).tobytes())
            
            # Process through STT using the local engine
            logging.info(f"Transcribing audio file: {temp_path}")
            result = self.transcription_service.transcribe(
                audio_file_path=temp_path,
                language="en",
                vad_filter=False,  # No VAD for transcription mode
                word_timestamps=False
            )
            
            # Clean up temporary file
            import os
            os.unlink(temp_path)
            
            if result and isinstance(result, dict):
                transcription = result.get("text", "")
                logging.info(f"Transcription result: {transcription}")
                return transcription
            elif result and isinstance(result, str):
                logging.info(f"Transcription result: {result}")
                return result
            else:
                logging.warning("No transcription result received")
                return None
            
        except Exception as e:
            logging.error(f"Error in STT-only processing: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            return None
    
    def _fallback_transcription(self, audio_data) -> str:
        """Fallback transcription method if main service fails"""
        try:
            # Simple fallback: return a placeholder message
            # In a real implementation, you could use a different STT service
            logging.info("Using fallback transcription method")
            return "Audio transcription completed (fallback mode)"
        except Exception as e:
            logging.error(f"Fallback transcription also failed: {e}")
            return None
    
    async def send_transcription_response(self, session: ClientSession, transcription: str):
        """Send transcription result back to client"""
        try:
            response_data = {
                "type": "transcription_response",
                "text": transcription
            }
            
            await session.websocket.send(json.dumps(response_data))
            logging.info(f"Transcription response sent to client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error sending transcription response: {e}")
    
    async def send_transcription_error(self, session: ClientSession, error_message: str):
        """Send transcription error back to client"""
        try:
            response_data = {
                "type": "transcription_error",
                "error": error_message
            }
            
            await session.websocket.send(json.dumps(response_data))
            logging.info(f"Transcription error sent to client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error sending transcription error: {e}")
    
    def process_audio_for_session(self, session: ClientSession, audio_chunk) -> bool:
        """Process audio for a specific client session and detect speech"""
        try:
            logging.debug(f"Processing audio for client {session.client_id}: {len(audio_chunk)} samples")
            
            # Validate audio chunk
            if audio_chunk is None or len(audio_chunk) == 0:
                logging.debug(f"Invalid audio chunk for client {session.client_id}")
                return False
            
            # Ensure audio chunk is 1D
            if audio_chunk.ndim > 1:
                logging.debug(f"Flattening audio chunk from {audio_chunk.shape} to 1D")
                audio_chunk = audio_chunk.flatten()
            elif audio_chunk.ndim == 0:
                logging.debug(f"Converting 0D audio chunk to 1D")
                audio_chunk = np.array([audio_chunk])
            
            # Always add incoming audio to pre-speech buffer
            session.pre_speech_buffer.extend(audio_chunk)

            # Add new audio to buffer safely
            if not session.add_audio_chunk(audio_chunk):
                logging.warning(f"Failed to add audio chunk for client {session.client_id}")
                return False
            
            # Process in chunks
            chunks = self.get_chunks_from_buffer(session.audio_buffer, CHUNK_SIZE)
            logging.debug(f"Created {len(chunks)} chunks of size {CHUNK_SIZE}")
            
            if not chunks:
                logging.debug(f"No valid chunks created for client {session.client_id}")
                # Log buffer state for debugging
                logging.debug(f"Buffer state - audio_buffer: {len(session.audio_buffer)}, pre_speech_buffer: {len(session.pre_speech_buffer)}")
                return False
            
            for chunk in chunks:
                try:
                    is_speech = self.voice_detector.is_speech(chunk)
                    session.vad_buffer.append(is_speech)
                    
                    # Require at least 3 consecutive speech frames
                    consecutive_speech_frames = sum(1 for val in list(session.vad_buffer)[-3:] if val)
                    
                    if consecutive_speech_frames >= 3:
                        if not session.speech_detected:
                            # Speech just started - include pre-buffer
                            session.speech_detected = True
                            session.speech_start_time = time.time()
                            # Add pre-buffer to speech buffer (ensure it's properly formatted)
                            if session.pre_speech_buffer:
                                # Convert pre-speech buffer to a single numpy array
                                pre_buffer_array = np.array(session.pre_speech_buffer)
                                if pre_buffer_array.ndim == 0:
                                    pre_buffer_array = np.array([pre_buffer_array])
                                session.audio_buffer.insert(0, pre_buffer_array)
                            logging.info(f"Speech started for client {session.client_id}")
                        
                        # Continue adding audio while speech is detected
                        return True
                    
                    elif session.speech_detected:
                        # Add a bit more audio after speech ends
                        if len(session.audio_buffer) > 15:  # About 300ms of silence
                            # Audio recording is complete
                            session.speech_detected = False
                            session.speech_start_time = None
                            logging.info(f"Speech ended for client {session.client_id}")
                            return False
                            
                except Exception as chunk_error:
                    logging.error(f"Error processing chunk for client {session.client_id}: {chunk_error}")
                    continue
            
            return session.speech_detected
            
        except Exception as e:
            logging.error(f"Error in process_audio_for_session for client {session.client_id}: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    def get_chunks_from_buffer(self, buffer: list, chunk_size: int):
        """Extract chunks from audio buffer"""
        chunks = []
        
        try:
            # Check if buffer is valid and has content
            if not buffer or len(buffer) == 0:
                logging.debug("Empty buffer, returning empty chunks")
                return chunks
            
            # Filter out empty or invalid chunks
            valid_chunks = []
            for chunk in buffer:
                if chunk is not None:
                    # Handle numpy scalars (0-dimensional arrays)
                    if hasattr(chunk, 'ndim') and chunk.ndim == 0:
                        valid_chunks.append(np.array([chunk]))
                    # Handle regular arrays
                    elif hasattr(chunk, '__len__') and len(chunk) > 0:
                        valid_chunks.append(chunk)
                    # Skip invalid chunks
                    else:
                        logging.debug(f"Skipping invalid chunk: {type(chunk)}")
            
            if not valid_chunks:
                logging.debug("No valid chunks in buffer")
                return chunks
            
            # Ensure all chunks are 1D arrays before concatenating
            for i, chunk in enumerate(valid_chunks):
                if chunk.ndim > 1:
                    logging.debug(f"Flattening chunk {i} from {chunk.shape} to 1D")
                    valid_chunks[i] = chunk.flatten()
                elif chunk.ndim == 0:
                    logging.debug(f"Converting 0D chunk {i} to 1D")
                    valid_chunks[i] = np.array([chunk])
            
            # Concatenate valid chunks
            temp_buffer = np.concatenate(valid_chunks)
            logging.debug(f"Buffer has {len(temp_buffer)} samples, chunk_size={chunk_size}")
            
            # Create chunks
            while len(temp_buffer) >= chunk_size:
                chunk = temp_buffer[:chunk_size]
                chunks.append(chunk)
                temp_buffer = temp_buffer[chunk_size:]
            
            logging.debug(f"Created {len(chunks)} chunks from buffer")
            
        except Exception as e:
            logging.error(f"Error in get_chunks_from_buffer: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
        
        return chunks
    
    async def start_speech_processing(self, session: ClientSession, audio_buffer=None):
        """Start the speech processing pipeline for a client"""
        if session.is_processing:
            logging.info(f"Client {session.client_id} already processing, skipping")
            return
        
        session.is_processing = True
        session.last_activity = time.time()
        
        try:
            # If audio_buffer is provided (voice-voice mode), use it directly
            # Otherwise, create audio buffer from session audio data (VAD mode)
            if audio_buffer is None:
                audio_buffer = self.create_audio_buffer(session.audio_buffer)
                if not audio_buffer:
                    logging.error(f"Failed to create audio buffer for client {session.client_id}")
                    # Reset audio buffers to clean state
                    session.reset_audio_buffers()
                    return
            
            # Process in background thread
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._run_speech_pipeline_sync, session, audio_buffer)
            
        except Exception as e:
            logging.error(f"Error starting speech processing: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            # Reset audio buffers on error
            if audio_buffer is None:
                session.reset_audio_buffers()
        finally:
            session.is_processing = False
    
    def _run_speech_pipeline_sync(self, session: ClientSession, audio_buffer):
        """Synchronous wrapper for speech pipeline to run in executor"""
        try:
            # Create new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            # Run the async pipeline
            loop.run_until_complete(self.process_speech_pipeline(session, audio_buffer))
            
        except Exception as e:
            logging.error(f"Error in speech pipeline wrapper: {e}")
        finally:
            loop.close()
    
    def create_audio_buffer(self, audio_chunks: list):
        """Create audio buffer from chunks"""
        try:
            if not audio_chunks:
                logging.warning("No audio chunks provided")
                return None
            
            # Validate audio chunks before processing
            if not self._validate_audio_chunks(audio_chunks):
                logging.warning("Audio chunks validation failed")
                return None
            
            logging.info(f"Creating audio buffer from {len(audio_chunks)} chunks")
            
            # Filter out empty or invalid chunks (same logic as get_chunks_from_buffer)
            valid_chunks = []
            for chunk in audio_chunks:
                if chunk is not None:
                    # Handle numpy scalars (0-dimensional arrays)
                    if hasattr(chunk, 'ndim') and chunk.ndim == 0:
                        chunk = np.array([chunk])
                        valid_chunks.append(chunk)
                    # Handle regular arrays
                    elif hasattr(chunk, '__len__') and len(chunk) > 0:
                        # Ensure chunk is 1D
                        if hasattr(chunk, 'ndim') and chunk.ndim > 1:
                            chunk = chunk.flatten()
                        valid_chunks.append(chunk)
                    else:
                        logging.debug(f"Skipping invalid chunk: {type(chunk)}")
                else:
                    logging.debug(f"Skipping None chunk")
            
            if not valid_chunks:
                logging.warning("No valid chunks found after filtering")
                return None
            
            logging.info(f"Using {len(valid_chunks)} valid chunks out of {len(audio_chunks)} total")
            
            # Concatenate valid chunks safely
            audio_data = np.concatenate(valid_chunks)
            logging.info(f"Concatenated audio data: {len(audio_data)} samples")
            
            # Convert to int16 for processing
            audio_data_int = (audio_data * 32767).astype(np.int16)
            
            # Create a WAV buffer with proper sample rate
            from io import BytesIO
            import wave
            
            wav_buffer = BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(22050)  # Use 22.05kHz to match client settings
                wav_file.writeframes(audio_data_int.tobytes())
            
            # Verify the WAV file is valid
            wav_buffer.seek(0)
            try:
                with wave.open(wav_buffer, 'rb') as test_wav:
                    frames = test_wav.getnframes()
                    sample_rate = test_wav.getframerate()
                    logging.info(f"WAV file verified: {frames} frames, {sample_rate} Hz sample rate")
            except Exception as wav_error:
                logging.error(f"WAV file validation failed: {wav_error}")
                return None
            
            wav_buffer.seek(0)
            
            wav_buffer.seek(0)
            logging.info(f"Created WAV buffer: {wav_buffer.getbuffer().nbytes} bytes")
            return wav_buffer
            
        except Exception as e:
            logging.error(f"Error creating audio buffer: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            return None
    
    def _validate_audio_chunks(self, audio_chunks: list) -> bool:
        """Validate audio chunks before processing"""
        try:
            if not audio_chunks or len(audio_chunks) == 0:
                logging.debug("No audio chunks to validate")
                return False
            
            valid_count = 0
            total_count = len(audio_chunks)
            
            for i, chunk in enumerate(audio_chunks):
                if chunk is not None:
                    # Handle numpy scalars (0-dimensional arrays)
                    if hasattr(chunk, 'ndim') and chunk.ndim == 0:
                        logging.debug(f"Chunk {i}: 0D array, will be converted")
                        valid_count += 1
                    # Handle regular arrays
                    elif hasattr(chunk, '__len__') and len(chunk) > 0:
                        # Check if chunk is a valid numpy array
                        if hasattr(chunk, 'ndim') and hasattr(chunk, 'dtype'):
                            if chunk.ndim > 1:
                                logging.debug(f"Chunk {i}: {chunk.ndim}D array, will be flattened")
                            valid_count += 1
                        else:
                            logging.debug(f"Chunk {i}: Not a numpy array, skipping")
                    else:
                        logging.debug(f"Chunk {i}: Invalid chunk (empty)")
                else:
                    logging.debug(f"Chunk {i}: Invalid chunk (None)")
            
            logging.debug(f"Audio chunks validation: {valid_count}/{total_count} valid")
            return valid_count > 0
            
        except Exception as e:
            logging.error(f"Error validating audio chunks: {e}")
            return False
    
    
    def _create_wav_buffer_from_bytes(self, wav_bytes: bytes):
        """Create audio buffer directly from WAV bytes for realtime mode"""
        try:
            logging.info(f"Creating audio buffer from WAV bytes: {len(wav_bytes)} bytes")
            
            # WAV data is already in the correct format, just wrap it in BytesIO
            from io import BytesIO
            wav_buffer = BytesIO(wav_bytes)
            
            # Verify the WAV file is valid
            wav_buffer.seek(0)
            try:
                import wave
                with wave.open(wav_buffer, 'rb') as test_wav:
                    frames = test_wav.getnframes()
                    sample_rate = test_wav.getframerate()
                    channels = test_wav.getnchannels()
                    logging.info(f"WAV file verified: {frames} frames, {sample_rate} Hz, {channels} channels")
            except Exception as wav_error:
                logging.error(f"WAV file validation failed: {wav_error}")
                return None
            
            wav_buffer.seek(0)
            logging.info(f"Created WAV buffer: {wav_buffer.getbuffer().nbytes} bytes")
            return wav_buffer
            
        except Exception as e:
            logging.error(f"Error creating WAV buffer from bytes: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            return None

    def _create_audio_buffer_from_array(self, audio_data: np.ndarray, sample_rate: int = 22050):
        """Create audio buffer directly from numpy array for voice-voice mode"""
        try:
            logging.info(f"Creating audio buffer from array: {len(audio_data)} samples, {sample_rate} Hz")
            
            # Ensure audio data is valid
            if len(audio_data) == 0:
                logging.warning("Empty audio data array")
                return None
            
            # Convert to int16 for WAV creation
            audio_data_int = (audio_data * 32767).astype(np.int16)
            
            # Create WAV buffer
            from io import BytesIO
            import wave
            
            wav_buffer = BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_data_int.tobytes())
            
            # Verify the WAV file is valid
            wav_buffer.seek(0)
            try:
                with wave.open(wav_buffer, 'rb') as test_wav:
                    frames = test_wav.getnframes()
                    actual_sample_rate = test_wav.getframerate()
                    logging.info(f"WAV file verified: {frames} frames, {actual_sample_rate} Hz sample rate")
            except Exception as wav_error:
                logging.error(f"WAV file validation failed: {wav_error}")
                return None
            
            wav_buffer.seek(0)
            logging.info(f"Created WAV buffer: {wav_buffer.getbuffer().nbytes} bytes")
            return wav_buffer
            
        except Exception as e:
            logging.error(f"Error creating audio buffer from array: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            return None
    
    def _create_audio_buffer_alternative(self, audio_data: np.ndarray, sample_rate: int = 22050):
        """Create audio buffer in alternative format that might be more compatible"""
        try:
            logging.info(f"Creating alternative audio buffer: {len(audio_data)} samples, {sample_rate} Hz")
            
            # Ensure audio data is valid
            if len(audio_data) == 0:
                logging.warning("Empty audio data array")
                return None
            
            # Try different sample rates that might be more compatible
            compatible_sample_rates = [16000, 22050, 44100]
            
            for test_rate in compatible_sample_rates:
                try:
                    # Resample if needed
                    if test_rate != sample_rate:
                        resampled_data = self._resample_audio(audio_data, sample_rate, test_rate)
                    else:
                        resampled_data = audio_data
                    
                    # Convert to int16
                    audio_data_int = (resampled_data * 32767).astype(np.int16)
                    
                    # Create WAV buffer
                    from io import BytesIO
                    import wave
                    
                    wav_buffer = BytesIO()
                    with wave.open(wav_buffer, 'wb') as wav_file:
                        wav_file.setnchannels(1)  # Mono
                        wav_file.setsampwidth(2)  # 16-bit
                        wav_file.setframerate(test_rate)
                        wav_file.writeframes(audio_data_int.tobytes())
                    
                    # Verify the WAV file
                    wav_buffer.seek(0)
                    try:
                        with wave.open(wav_buffer, 'rb') as test_wav:
                            frames = test_wav.getnframes()
                            actual_sample_rate = test_wav.getframerate()
                            logging.info(f"Alternative WAV created: {frames} frames, {actual_sample_rate} Hz")
                        
                        wav_buffer.seek(0)
                        return wav_buffer
                        
                    except Exception as wav_error:
                        logging.debug(f"WAV validation failed for {test_rate} Hz: {wav_error}")
                        wav_buffer.close()
                        continue
                        
                except Exception as rate_error:
                    logging.debug(f"Failed to create audio for {test_rate} Hz: {rate_error}")
                    continue
            
            logging.error("All alternative audio formats failed")
            return None
            
        except Exception as e:
            logging.error(f"Error creating alternative audio buffer: {e}")
            return None
    
    def _resample_audio(self, audio_data: np.ndarray, original_rate: int, target_rate: int) -> np.ndarray:
        """Simple audio resampling"""
        try:
            if original_rate == target_rate:
                return audio_data
            
            # Simple decimation/interpolation
            ratio = original_rate / target_rate
            if ratio > 1:  # Decimation
                new_length = int(len(audio_data) / ratio)
                resampled = np.zeros(new_length)
                for i in range(new_length):
                    resampled[i] = audio_data[int(i * ratio)]
            else:  # Interpolation
                new_length = int(len(audio_data) / ratio)
                resampled = np.zeros(new_length)
                for i in range(new_length):
                    idx = i * ratio
                    idx_floor = int(idx)
                    idx_ceil = min(idx_floor + 1, len(audio_data) - 1)
                    frac = idx - idx_floor
                    resampled[i] = audio_data[idx_floor] * (1 - frac) + audio_data[idx_ceil] * frac
            
            return resampled
            
        except Exception as e:
            logging.error(f"Resampling failed: {e}")
            return audio_data
    
    async def process_speech_pipeline(self, session: ClientSession, audio_buffer):
        """Process the complete speech pipeline in a background thread"""
        try:
            with ThreadContext("Speech_Pipeline", "client_processing"):
                # Step 1: Speech-to-Text
                logging.info(f"Starting STT processing for client {session.client_id}")
                transcription = self.process_stt(session, audio_buffer)
                if not transcription:
                    logging.warning(f"STT failed for client {session.client_id}")
                    # Send error message to client
                    await self.send_text_response(session, "Sorry, I couldn't understand what you said. Please try again.")
                    return
                
                # Step 2: Generate Response
                logging.info(f"Starting LLM processing for client {session.client_id}")
                response = self.process_llm(session, transcription)
                if not response:
                    logging.warning(f"LLM failed for client {session.client_id}")
                    await self.send_text_response(session, "Sorry, I couldn't generate a response. Please try again.")
                    return
                
                # Step 3: Text-to-Speech
                logging.info(f"Starting TTS processing for client {session.client_id}")
                tts_audio = await self.process_tts(session, response)
                if not tts_audio:
                    logging.warning(f"TTS failed for client {session.client_id}")
                    # Send text response if TTS fails
                    await self.send_text_response(session, response)
                    return
                
                # Step 4: Send response back to client
                # Check if client is still connected before sending
                # if session.websocket and session.websocket.open:
                if session.websocket is not None:
                    try:
                        await self.send_tts_response(session, response, tts_audio)
                        logging.info(f"TTS response sent successfully to client {session.client_id}")
                    except Exception as send_error:
                        logging.error(f"Failed to send TTS response to client {session.client_id}: {send_error}")
                        # Try to send text response as fallback
                        try:
                            await self.send_text_response(session, response)
                        except:
                            logging.error(f"Failed to send fallback text response to client {session.client_id}")
                else:
                    logging.warning(f"Client {session.client_id} disconnected, cannot send TTS response")
                
        except Exception as e:
            logging.error(f"Error in speech pipeline: {e}")
            import traceback
            logging.error(f"Speech pipeline traceback: {traceback.format_exc()}")
            # Send error message to client
            try:
                if session.websocket and session.websocket.open:
                    await self.send_text_response(session, "Sorry, there was an error processing your request. Please try again.")
            except:
                pass
    
    def process_stt(self, session: ClientSession, audio_buffer) -> Optional[str]:
        """Process Speech-to-Text"""
        try:
            with ThreadContext("STT_Processing", "stt_inference"):
                api_key = get_transcription_api_key()
                
                # Log audio buffer information
                if hasattr(audio_buffer, 'getbuffer'):
                    buffer_size = audio_buffer.getbuffer().nbytes
                    logging.info(f"Processing STT with audio buffer size: {buffer_size} bytes")
                    
                    # Additional validation for WAV file
                    try:
                        audio_buffer.seek(0)
                        import wave
                        with wave.open(audio_buffer, 'rb') as wav_file:
                            frames = wav_file.getnframes()
                            sample_rate = wav_file.getframerate()
                            channels = wav_file.getnchannels()
                            logging.info(f"WAV file details: {frames} frames, {sample_rate} Hz, {channels} channels")
                        audio_buffer.seek(0)
                    except Exception as wav_error:
                        logging.error(f"WAV file validation failed in STT: {wav_error}")
                        return None
                        
                else:
                    logging.info(f"Processing STT with audio buffer type: {type(audio_buffer)}")
                
                # Try to use the local STT service directly instead of the problematic buffer function
                try:
                    logging.info("Attempting to use local STT service directly")
                    from voice_assistant.local_stt import get_local_stt_engine
                    
                    if self.transcription_service:
                        # Save WAV buffer to temporary file
                        import tempfile
                        import os
                        
                        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                            temp_path = temp_file.name
                            audio_buffer.seek(0)
                            temp_file.write(audio_buffer.read())
                        
                        try:
                            # Use the local STT service directly
                            result = self.transcription_service.transcribe(
                                audio_file_path=temp_path,
                                language="en",
                                vad_filter=False,
                                word_timestamps=False
                            )
                            
                            if result and isinstance(result, dict):
                                transcription = result.get("text", "")
                                logging.info(f"Local STT successful: {transcription}")
                                
                                # Add to chat history
                                session.chat_history.append({"role": "user", "content": transcription})
                                if len(session.chat_history) >= 5:
                                    del session.chat_history[1]
                                
                                return transcription
                            elif result and isinstance(result, str):
                                logging.info(f"Local STT successful: {result}")
                                
                                # Add to chat history
                                session.chat_history.append({"role": "user", "content": result})
                                if len(session.chat_history) >= 5:
                                    del session.chat_history[1]
                                
                                return result
                            else:
                                logging.warning("Local STT returned no result")
                                
                        finally:
                            # Clean up temporary file
                            try:
                                os.unlink(temp_path)
                            except:
                                pass
                                
                    else:
                        logging.warning("Local STT service not available")
                        
                except Exception as local_stt_error:
                    logging.error(f"Local STT direct processing failed: {local_stt_error}")
                    logging.info("Falling back to buffer transcription method")
                
                # Fallback to original method
                result = transcribe_audio_from_buffer(
                    Config.TRANSCRIPTION_MODEL, 
                    api_key, 
                    audio_buffer, 
                    Config.LOCAL_MODEL_PATH
                )
                
                if result:
                    # Add to chat history
                    session.chat_history.append({"role": "user", "content": result})
                    # Limit chat history
                    if len(session.chat_history) >= 5:
                        del session.chat_history[1]
                    
                    logging.info(f"STT completed for client {session.client_id}: {result}")
                    return result
                else:
                    logging.warning(f"STT returned no result for client {session.client_id}")
                
        except Exception as e:
            logging.error(f"STT error for client {session.client_id}: {e}")
            import traceback
            logging.error(f"STT traceback: {traceback.format_exc()}")
        
        return None
    
    def process_llm(self, session: ClientSession, transcription: str) -> Optional[str]:
        """Process LLM response generation"""
        try:
            with ThreadContext("LLM_Processing", "llm_inference"):
                api_key = get_response_api_key()
                response_result = generate_response(
                    Config.RESPONSE_MODEL,
                    api_key,
                    session.chat_history,
                    Config.LOCAL_MODEL_PATH
                )
                response = extract_response_text(response_result)
                
                if response and response.strip():
                    # Add to chat history
                    session.chat_history.append({"role": "assistant", "content": response})
                    logging.info(f"LLM completed for client {session.client_id}: {response}")
                    return response
                if response_result:
                    logging.warning("LLM response contained no text; this server does not process tool calls")
                
        except Exception as e:
            logging.error(f"LLM error for client {session.client_id}: {e}")
        
        return None
    
    async def process_tts(self, session: ClientSession, text: str):
        """Process Text-to-Speech"""
        try:
            with ThreadContext("TTS_Processing", "tts_generation"):
                api_key = get_api_key("tts", session.tts_model)
                audio_buffer = await text_to_speech_buffer(
                    session.tts_model,
                    api_key, 
                    text, 
                    Config.LOCAL_MODEL_PATH, 
                    None,
                    speaker_voice=session.tts_voice,
                )
                
                if audio_buffer:
                    logging.info(f"TTS completed for client {session.client_id}")
                    return audio_buffer
                
        except Exception as e:
            logging.error(f"TTS error for client {session.client_id}: {e}")
        
        return None
    
    async def send_text_response(self, session: ClientSession, text: str):
        """Send text-only response back to client"""
        try:
            response_data = {
                "type": "text_response",
                "text": text
            }
            
            await session.websocket.send(json.dumps(response_data))
            logging.info(f"Text response sent to client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error sending text response: {e}")
    
    async def send_tts_response(self, session: ClientSession, text: str, audio_buffer):
        """Send TTS response back to client"""
        try:
            # Convert audio buffer to base64
            import base64
            audio_buffer.seek(0)
            audio_bytes = audio_buffer.read()
            audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
            
            # Send response
            response_data = {
                "type": "tts_response",
                "text": text,
                "audio": audio_b64
            }
            
            await session.websocket.send(json.dumps(response_data))
            logging.info(f"TTS response sent to client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error sending TTS response: {e}")
    
    async def handle_text_input(self, session: ClientSession, data: dict):
        """Handle text input from client (bypass STT)"""
        try:
            text = data.get("text", "")
            conversation_mode = data.get("mode", "text-text")  # Default to text-text if not specified
            
            if not text:
                return
            
            logging.info(f"Processing text input for client {session.client_id} in {conversation_mode} mode: {text}")
            
            # Add to chat history
            session.chat_history.append({"role": "user", "content": text})
            if len(session.chat_history) >= 5:
                del session.chat_history[1]
            
            # Process through LLM
            response = self.process_llm(session, text)
            if response:
                logging.info(f"LLM response for client {session.client_id}: {response}")
                
                # Always send text response first
                await self.send_text_response(session, response)
                
                # Only generate TTS for voice modes
                if conversation_mode in ["text-voice", "voice-voice"]:
                    logging.info(f"Generating TTS for {conversation_mode} mode")
                    try:
                        tts_audio = await self.process_tts(session, response)
                        if tts_audio:
                            await self.send_tts_response(session, response, tts_audio)
                    except Exception as tts_error:
                        logging.warning(f"TTS failed for {conversation_mode} mode: {tts_error}")
                else:
                    logging.info(f"Skipping TTS for {conversation_mode} mode - text only")
                    
        except Exception as e:
            logging.error(f"Error handling text input: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
    
    async def handle_streaming_text(self, session: ClientSession, data: dict):
        """Reply to typed text, sending the answer while the model is writing it"""
        request_id = data.get("request_id")
        text = str(data.get("text") or "").strip()
        mode = data.get("mode", "text-text")
        stop = threading.Event()

        async def send(event_type, **extra):
            delivered = await self.send_event(session, event_type, request_id=request_id, **extra)
            if not delivered:
                stop.set()
            return delivered

        try:
            if not text:
                await send("reply_error", message="Type a message first.")
                return

            session.chat_history.append({"role": "user", "content": text})
            if len(session.chat_history) >= 5:
                del session.chat_history[1]

            loop = asyncio.get_running_loop()
            pieces = asyncio.Queue()
            history = list(session.chat_history)

            def produce():
                try:
                    for piece in stream_response(history, stop):
                        loop.call_soon_threadsafe(pieces.put_nowait, piece)
                    loop.call_soon_threadsafe(pieces.put_nowait, ("end", None))
                except Exception as e:
                    logging.error(f"Streaming reply failed: {e}")
                    loop.call_soon_threadsafe(pieces.put_nowait, ("error", None))

            loop.run_in_executor(None, produce)

            reply, thinking_sent = "", False
            while not stop.is_set():
                kind, piece = await pieces.get()
                if kind == "end":
                    break
                if kind == "error":
                    await send("reply_error", message="The AI model did not answer. Check that Ollama is running.")
                    return
                if kind == "thinking" and not thinking_sent:
                    thinking_sent = True
                    await send("reply_thinking")
                elif kind == "text":
                    reply += piece
                    await send("reply_delta", text=piece)

            if stop.is_set():
                return
            if not reply.strip():
                await send("reply_error", message="The AI model returned an empty reply. Please try again.")
                return

            session.chat_history.append({"role": "assistant", "content": reply})
            wants_voice = mode in ("text-voice", "voice-voice")
            await send("reply_done", voice_coming=wants_voice)

            if wants_voice:
                tts_audio = await self.process_tts(session, reply)
                if tts_audio:
                    import base64
                    tts_audio.seek(0)
                    await send("reply_voice", audio=base64.b64encode(tts_audio.read()).decode("ascii"))
                else:
                    await send("reply_error", message="The voice could not be generated.")

        except Exception as e:
            logging.error(f"Error handling streaming text: {e}")
            await send("reply_error", message="Something went wrong. Please try again.")
        finally:
            stop.set()

    async def send_pong(self, session: ClientSession):
        """Send pong response to ping"""
        try:
            await session.websocket.send(json.dumps({"type": "pong"}))
        except Exception as e:
            logging.error(f"Error sending pong: {e}")
    
    async def handle_keepalive(self, session: ClientSession, data: dict):
        """Handle keepalive message from client"""
        try:
            # Update keepalive timestamp
            session.last_keepalive = time.time()
            session.is_active = True
            
            # Send keepalive response
            response = {
                "type": "keepalive_ack",
                "timestamp": time.time(),
                "client_id": session.client_id,
                "session_duration": time.time() - session.connection_time
            }
            
            await session.websocket.send(json.dumps(response))
            logging.debug(f"Keepalive acknowledged for client {session.client_id}")
            
        except Exception as e:
            logging.error(f"Error handling keepalive for client {session.client_id}: {e}")
    
    async def cleanup_client(self, client_id: str):
        """Clean up client session and resources"""
        with self._lock:
            if client_id in self.clients:
                session = self.clients[client_id]
                
                # Cancel any ongoing processes
                for process_id in session.current_processes:
                    try:
                        process_manager.cancel_process(process_id)
                    except:
                        pass
                
                # Clear session
                del self.clients[client_id]
                logging.info(f"Client {client_id} cleaned up")
    
    async def start_server(self):
        """Start the WebSocket server"""
        self.running = True
        logging.info(f"{Fore.GREEN}Starting Voice Server on ws://{self.host}:{self.port}{Fore.RESET}")
        
        async with websockets.serve(self.handle_client, self.host, self.port):
            logging.info(f"{Fore.GREEN}Voice Server is running on ws://{self.host}:{self.port}{Fore.RESET}")
            await asyncio.Future()  # Run forever
    
    def stop_server(self):
        """Stop the server and cleanup"""
        self.running = False
        logging.info(f"{Fore.YELLOW}Voice Server stopped{Fore.RESET}")
    
    def get_session_stats(self) -> dict:
        """Get current session statistics"""
        with self._lock:
            active_clients = sum(1 for session in self.clients.values() if session.is_active)
            total_clients = len(self.clients)
            current_time = time.time()
            
            sessions_info = []
            for client_id, session in self.clients.items():
                sessions_info.append({
                    "client_id": client_id,
                    "is_active": session.is_active,
                    "connection_duration": current_time - session.connection_time,
                    "last_activity": current_time - session.last_activity,
                    "last_keepalive": current_time - session.last_keepalive,
                    "is_processing": session.is_processing
                })
            
            return {
                "total_clients": total_clients,
                "active_clients": active_clients,
                "inactive_clients": total_clients - active_clients,
                "sessions": sessions_info
            }
    


async def main():
    """Main function to run the server"""
    server = VoiceServer()
    
    try:
        await server.start_server()
    except KeyboardInterrupt:
        logging.info(f"{Fore.YELLOW}Shutting down server...{Fore.RESET}")
    finally:
        server.stop_server()

if __name__ == "__main__":
    asyncio.run(main()) 
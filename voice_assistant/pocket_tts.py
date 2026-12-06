import logging
import threading
from io import BytesIO

import numpy as np
from scipy.io import wavfile


class PocketTTSEngine:
    """Generate WAV audio with a cached Pocket TTS model and voice state."""

    def __init__(self, model=None):
        self._model = model
        self._voice_states = {}
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            try:
                from pocket_tts import TTSModel
            except ModuleNotFoundError as exc:
                if exc.name != "pocket_tts":
                    raise
                raise ImportError(
                    "Pocket TTS is not installed. Install it with `pip install pocket-tts`."
                ) from exc

            logging.info("Loading Pocket TTS model")
            self._model = TTSModel.load_model()

    def generate_audio_buffer(self, text, voice="alba", cancellation_event=None):
        if cancellation_event and cancellation_event.is_set():
            return None
        if not text or not text.strip():
            return None

        with self._lock:
            self._load_model()

            if cancellation_event and cancellation_event.is_set():
                return None

            if voice not in self._voice_states:
                self._voice_states[voice] = self._model.get_state_for_audio_prompt(voice)

            audio = self._model.generate_audio(self._voice_states[voice], text)
            if cancellation_event and cancellation_event.is_set():
                return None

            samples = audio.detach().cpu().numpy()
            pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
            buffer = BytesIO()
            wavfile.write(buffer, self._model.sample_rate, pcm)
            buffer.seek(0)
            return buffer


_global_engine = None
_global_engine_lock = threading.Lock()


def get_pocket_tts_engine():
    global _global_engine

    with _global_engine_lock:
        if _global_engine is None:
            _global_engine = PocketTTSEngine()
        return _global_engine

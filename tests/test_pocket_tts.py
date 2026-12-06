import threading
import unittest

import numpy as np
from scipy.io import wavfile

from voice_assistant.pocket_tts import PocketTTSEngine


class FakeTensor:
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.array([-1.0, 0.0, 1.0], dtype=np.float32)


class FakeModel:
    sample_rate = 24000

    def __init__(self):
        self.voice_prompts = []
        self.generated = []

    def get_state_for_audio_prompt(self, voice):
        self.voice_prompts.append(voice)
        return voice

    def generate_audio(self, voice_state, text):
        self.generated.append((voice_state, text))
        return FakeTensor()


class PocketTTSEngineTests(unittest.TestCase):
    def test_generates_pcm_wav_and_reuses_voice_state(self):
        model = FakeModel()
        engine = PocketTTSEngine(model=model)

        first_buffer = engine.generate_audio_buffer("Hello.", voice="alba")
        second_buffer = engine.generate_audio_buffer("Again.", voice="alba")

        sample_rate, samples = wavfile.read(first_buffer)
        self.assertEqual(sample_rate, 24000)
        np.testing.assert_array_equal(samples, np.array([-32767, 0, 32767], dtype=np.int16))
        self.assertEqual(model.voice_prompts, ["alba"])
        self.assertEqual(model.generated, [("alba", "Hello."), ("alba", "Again.")])
        self.assertIsNotNone(second_buffer)

    def test_skips_generation_when_cancelled_or_text_is_empty(self):
        model = FakeModel()
        engine = PocketTTSEngine(model=model)
        cancellation_event = threading.Event()
        cancellation_event.set()

        self.assertIsNone(engine.generate_audio_buffer("Hello.", cancellation_event=cancellation_event))
        self.assertIsNone(engine.generate_audio_buffer("  "))
        self.assertEqual(model.generated, [])


if __name__ == "__main__":
    unittest.main()

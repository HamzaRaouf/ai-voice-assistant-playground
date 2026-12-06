import unittest
from unittest.mock import patch

from voice_assistant.config import Config


class TtsConfigurationTests(unittest.TestCase):
    def test_accepts_installed_engine_and_valid_speaker(self):
        availability = {
            "pocket_tts_local": {"available": True, "reason": None},
            "kokoro_local": {"available": False, "reason": "Kokoro is not installed."},
        }

        with patch.object(Config, "get_tts_availability", return_value=availability):
            self.assertIsNone(
                Config.validate_tts_selection("pocket_tts_local", "alba")
            )

    def test_rejects_unavailable_engine_and_invalid_speaker(self):
        availability = {
            "pocket_tts_local": {"available": True, "reason": None},
            "kokoro_local": {"available": False, "reason": "Kokoro is not installed."},
        }

        with patch.object(Config, "get_tts_availability", return_value=availability):
            self.assertEqual(
                Config.validate_tts_selection("kokoro_local", "af_jessica"),
                "Kokoro is not installed.",
            )
            self.assertIn(
                "not a valid speaker",
                Config.validate_tts_selection("pocket_tts_local", "af_jessica"),
            )
            self.assertIn(
                "Choose Pocket TTS or Kokoro",
                Config.validate_tts_selection("unknown", "voice"),
            )


if __name__ == "__main__":
    unittest.main()

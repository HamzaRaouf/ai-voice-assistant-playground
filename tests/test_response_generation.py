import unittest

from openai.types.chat import ChatCompletionMessage

from voice_assistant.response_generation import extract_response_text


class ExtractResponseTextTests(unittest.TestCase):
    def test_extracts_text_from_ollama_message(self):
        response = ChatCompletionMessage(role="assistant", content="Hello there")

        self.assertEqual(extract_response_text(response), "Hello there")

    def test_preserves_string_and_none_responses(self):
        self.assertEqual(extract_response_text("Hello there"), "Hello there")
        self.assertIsNone(extract_response_text(None))

    def test_returns_none_for_tool_message_without_text(self):
        response = ChatCompletionMessage(role="assistant", content=None)

        self.assertIsNone(extract_response_text(response))


if __name__ == "__main__":
    unittest.main()

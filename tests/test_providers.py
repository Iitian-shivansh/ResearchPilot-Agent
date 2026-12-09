from unittest import TestCase
from unittest.mock import patch

from src.harness.providers import get_provider, make_chat_model, model_label
from src.harness.replay import SECRET_ENV_VARS


class TestProviders(TestCase):
    def test_cerebras_serves_the_same_qwen_model_as_groq(self):
        self.assertEqual(model_label("groq"), "groq:qwen/qwen3.8-27b")
        self.assertEqual(model_label("cerebras"), "cerebras:qwen-3.8-27b")
        self.assertEqual(model_label("cerebras", "gpt-oss-120b"), "cerebras:gpt-oss-120b")

    def test_unknown_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            get_provider("nonexistent")

    def test_cerebras_client_points_at_cerebras_with_bounded_timeout(self):
        with patch.dict("os.environ", {"CEREBRAS_API_KEY": "test-key-not-real"}):
            llm = make_chat_model("cerebras")
        self.assertEqual(type(llm).__name__, "ChatOpenAI")
        self.assertEqual(llm.model_name, "qwen-3.8-27b")
        self.assertIn("api.cerebras.ai", str(llm.openai_api_base))
        self.assertEqual(llm.temperature, 0)
        self.assertEqual(llm.request_timeout, 120)

    def test_every_provider_key_is_scrubbed_from_cassettes(self):
        for name in ("groq", "cerebras"):
            self.assertIn(get_provider(name).api_key_env, SECRET_ENV_VARS)

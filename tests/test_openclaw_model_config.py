import importlib
import os
import unittest
from unittest.mock import patch


class OpenClawModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = importlib.import_module("config")

    def test_openclaw_provider_model_shorthand_sets_provider_model(self):
        with patch.dict(
            os.environ,
            {
                "DEFAULT_MODEL": "openclaw/openai-codex/gpt-5.5",
                "OPENCLAW_PROXY_PORT": "8080",
            },
            clear=False,
        ):
            os.environ.pop("OPENCLAW_PROVIDER_MODEL", None)

            model = self.config.get_default_model()

            self.assertEqual(
                os.environ["OPENCLAW_PROVIDER_MODEL"], "openai-codex/gpt-5.5"
            )
            self.assertEqual(getattr(model, "model", None), "openclaw:main")
            self.assertEqual(
                getattr(model, "_agency_swarm_usage_model_name", None),
                "openai-codex/gpt-5.5",
            )
            self.assertTrue(self.config.is_openclaw_provider())
            self.assertTrue(self.config.is_openai_provider())

    def test_litellm_provider_model_still_routes_through_litellm(self):
        with patch.dict(
            os.environ, {"DEFAULT_MODEL": "litellm/gemini/gemini-3-flash"}, clear=False
        ):
            model = self.config.get_default_model()

            self.assertEqual(getattr(model, "model", None), "gemini/gemini-3-flash")
            self.assertFalse(self.config.is_openclaw_provider())
            self.assertFalse(self.config.is_openai_provider())


if __name__ == "__main__":
    unittest.main()

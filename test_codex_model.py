#!/usr/bin/env python3

import importlib.util
import pathlib
import unittest


MODULE_PATH = pathlib.Path(__file__).with_name("codex-model.py")
SPEC = importlib.util.spec_from_file_location("codex_model", MODULE_PATH)
CODEX_MODEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CODEX_MODEL)


class SelectLatestModelTest(unittest.TestCase):
    def test_selects_highest_version(self):
        self.assertEqual(
            CODEX_MODEL.select_latest_model(
                ["gpt-5.6-sol", "gpt-6.2-astra", "gpt-6.3-astra"]
            ),
            "gpt-6.3-astra",
        )

    def test_prefers_astra_for_same_version(self):
        self.assertEqual(
            CODEX_MODEL.select_latest_model(
                ["gpt-6.3-luna", "gpt-6.3-sol", "gpt-6.3-astra"]
            ),
            "gpt-6.3-astra",
        )

    def test_ignores_specialized_variants(self):
        self.assertEqual(
            CODEX_MODEL.select_latest_model(
                ["gpt-7-mini", "gpt-realtime-8", "gpt-6.3-astra"]
            ),
            "gpt-6.3-astra",
        )

    def test_accepts_future_full_model_variants(self):
        self.assertEqual(
            CODEX_MODEL.select_latest_model(["gpt-6.3-astra", "gpt-6.4-nova"]),
            "gpt-6.4-nova",
        )

    def test_fails_without_supported_models(self):
        with self.assertRaisesRegex(ValueError, "no supported full GPT models"):
            CODEX_MODEL.select_latest_model(["gpt-7-mini", "o4-mini"])


if __name__ == "__main__":
    unittest.main()

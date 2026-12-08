"""Unit tests that do not require model files or inference hardware."""

import os
import unittest
from unittest import mock

import server


class VoiceStableTextTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(server.voice_stable_text(""), "")

    def test_whitespace_only(self):
        self.assertEqual(server.voice_stable_text("   \n\t"), "")

    def test_single_word_is_withheld(self):
        self.assertEqual(server.voice_stable_text("привет"), "")

    def test_complete_words_are_returned(self):
        self.assertEqual(server.voice_stable_text("привет мир"), "привет")

    def test_several_complete_words(self):
        self.assertEqual(server.voice_stable_text("один два три"), "один два")

    def test_trailing_space_still_withholds_the_last_word(self):
        self.assertEqual(server.voice_stable_text("привет мир "), "привет")

    def test_leading_space_is_ignored(self):
        self.assertEqual(server.voice_stable_text("  привет мир"), "привет")


class VoiceMonotoneDraftTests(unittest.TestCase):
    def test_extension_keeps_the_shown_draft(self):
        self.assertEqual(
            server.voice_monotone_draft("привет мир", "привет", "привет ми"),
            "привет ми",
        )

    def test_growing_draft_is_passed_through(self):
        self.assertEqual(
            server.voice_monotone_draft(
                "привет мир как", "привет мир", "привет ми"
            ),
            "привет мир",
        )

    def test_revision_is_passed_through(self):
        self.assertEqual(
            server.voice_monotone_draft("привет всем", "привет", "привет ми"),
            "привет",
        )

    def test_empty_previous_draft(self):
        self.assertEqual(server.voice_monotone_draft("привет", "", ""), "")


class EnvTests(unittest.TestCase):
    def test_voice_prefix_is_read(self):
        with mock.patch.dict(os.environ, {"VOICE_TEST_VALUE": "voice"}):
            self.assertEqual(server.env("TEST_VALUE", "default"), "voice")

    def test_default_is_used_when_missing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(server.env("TEST_VALUE", "default"), "default")

    def test_other_prefix_is_not_read(self):
        with mock.patch.dict(os.environ, {"OTHER_TEST_VALUE": "legacy"}, clear=True):
            self.assertEqual(server.env("TEST_VALUE", "default"), "default")


class NormalizeLanguageTests(unittest.TestCase):
    def test_supported_code(self):
        self.assertEqual(server.normalize_language("ru"), "ru")

    def test_alias(self):
        self.assertEqual(server.normalize_language("russian"), "ru")

    def test_cyrillic_alias(self):
        self.assertEqual(server.normalize_language("русский"), "ru")

    def test_unknown_falls_back_to_default(self):
        self.assertEqual(
            server.normalize_language("not-a-language"),
            server.STT_DEFAULT_LANGUAGE,
        )

    def test_empty_falls_back_to_default(self):
        self.assertEqual(
            server.normalize_language(None),
            server.STT_DEFAULT_LANGUAGE,
        )


class HealthPayloadTests(unittest.TestCase):
    def test_unloaded_model(self):
        state = {
            "model": None,
            "model_name": None,
            "model_error": "boom",
        }
        with mock.patch.dict(server._state, state, clear=True):
            payload = server.health_payload()
        self.assertEqual(
            payload,
            {
                "ok": False,
                "backend": server.STT_BACKEND,
                "model": None,
                "model_loaded": False,
                "model_error": "boom",
            },
        )

    def test_loaded_model(self):
        state = {
            "model": object(),
            "model_name": "gigaam-v4-rnnt:e2e:ctx320:onnx-npu",
            "model_error": None,
        }
        with mock.patch.dict(server._state, state, clear=True):
            payload = server.health_payload()
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["model_loaded"])
        self.assertEqual(payload["model"], state["model_name"])
        self.assertIsNone(payload["model_error"])


if __name__ == "__main__":
    unittest.main()

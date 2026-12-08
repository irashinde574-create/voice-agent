"""Unit tests for STT skip, Groq retries, and TTS fallback."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from groq import APITimeoutError, RateLimitError

from app import llm, tts
from main import run_turn


def _rate_limit_error() -> RateLimitError:
    request = MagicMock()
    response = MagicMock()
    response.headers = {"retry-after": "0"}
    response.status_code = 429
    return RateLimitError("rate limited", response=response, body=None)


class ChatTests(unittest.TestCase):
    def setUp(self) -> None:
        llm._client = MagicMock()

    def tearDown(self) -> None:
        llm._client = None

    def test_chat_returns_reply(self) -> None:
        llm._client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))]
        )
        self.assertEqual(llm.chat("hi"), "hello")

    def test_chat_retries_then_falls_back(self) -> None:
        ok = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="fallback ok"))]
        )
        llm._client.chat.completions.create.side_effect = [
            _rate_limit_error(),
            _rate_limit_error(),
            _rate_limit_error(),
            ok,
        ]
        with patch("app.llm.time.sleep"):
            self.assertEqual(llm.chat("hi"), "fallback ok")
        models = [
            call.kwargs["model"]
            for call in llm._client.chat.completions.create.call_args_list
        ]
        self.assertEqual(models.count(llm.PRIMARY_MODEL), 3)
        self.assertEqual(models[-1], llm.FALLBACK_MODEL)

    def test_chat_retries_timeout(self) -> None:
        request = MagicMock()
        ok = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="later"))]
        )
        llm._client.chat.completions.create.side_effect = [
            APITimeoutError(request=request),
            ok,
        ]
        with patch("app.llm.time.sleep"):
            self.assertEqual(llm.chat("hi"), "later")


class SpeakTests(unittest.TestCase):
    def setUp(self) -> None:
        tts._kokoro_pipeline = None
        tts._pyttsx3_engine = None

    def test_speak_uses_kokoro(self) -> None:
        pipeline = MagicMock(return_value=[(0, 0, [0.1])])
        with (
            patch("app.tts._get_kokoro", return_value=pipeline),
            patch("app.tts.sd.play") as play,
            patch("app.tts.sd.wait") as wait,
        ):
            tts.speak("hello")
        play.assert_called_once()
        wait.assert_called_once()

    def test_speak_falls_back_to_pyttsx3(self) -> None:
        engine = MagicMock()
        with (
            patch("app.tts._get_kokoro", side_effect=RuntimeError("no kokoro")),
            patch("pyttsx3.init", return_value=engine),
        ):
            tts.speak("hello")
        engine.say.assert_called_once_with("hello")
        engine.runAndWait.assert_called_once()

    def test_speak_skips_empty_text(self) -> None:
        with patch("app.tts._get_kokoro") as get_kokoro:
            tts.speak("")
        get_kokoro.assert_not_called()


class RunTurnTests(unittest.TestCase):
    def test_skips_llm_and_tts_on_empty_transcript(self) -> None:
        with (
            patch("main.record_audio", return_value=object()),
            patch("main.save_audio", return_value="clip.wav"),
            patch("main.transcribe", return_value=""),
            patch("main.os.unlink"),
            patch("main.chat") as chat,
            patch("main.speak") as speak,
        ):
            run_turn()
        chat.assert_not_called()
        speak.assert_not_called()


if __name__ == "__main__":
    unittest.main()

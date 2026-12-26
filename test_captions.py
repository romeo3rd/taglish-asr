"""Live-caption tests. No real audio devices or model downloads are used."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import audio_sources
from captions import Loader, Window
from live_asr import Caption, Captioner, FRAME, RATE, Recognizer
from taglish_decoder import search


class DecoderTests(unittest.TestCase):
    def test_repeats_require_blank(self):
        token = [(2, 1., "▁oo")]
        blank = [(0, 1., "")]
        self.assertEqual(search([token, token], {}), (2,))
        self.assertEqual(search([token, blank, token], {}), (2, 2))

    def test_word_score_can_resolve_close_alternatives(self):
        frames = [[(2, 1., "▁ing"), (3, .8, "▁ingay")], [(0, 1., "")]]
        self.assertEqual(search(frames, {}), (2,))
        self.assertEqual(search(frames, {"ingay": 1.}), (3,))

    def test_drafts_keep_fast_decoder(self):
        final = Mock(return_value="ang ingay")
        recognizer = Recognizer(lambda audio: "ang ing", final)
        engine = Captioner(recognizer, detector=lambda frame: True)
        drafts = list(engine.push(np.ones(RATE * 2, "f")))
        self.assertEqual(drafts[-1].text, "ang ing")
        final.assert_not_called()
        self.assertEqual(list(engine.finish())[0].text, "ang ingay")
        final.assert_called_once()


class CodeTests(unittest.TestCase):
    def test_only_final_code_uses_second_pass(self):
        recognizer = Recognizer(lambda audio: "pang code ay five tapos pindutin")
        recognizer.verify = Mock(return_value="Ang code ay 05 tapos pindating")
        engine = Captioner(recognizer, detector=lambda frame: True)
        drafts = list(engine.push(np.ones(RATE * 2, "f")))
        self.assertIn("five", drafts[-1].text)
        recognizer.verify.assert_not_called()
        self.assertEqual(list(engine.finish())[0].text, "pang code ay 05 tapos pindutin")

    def test_reject_unrelated_or_conflicting_numbers(self):
        recognizer = Recognizer(None)
        recognizer.verify = Mock(return_value="Ang code ay 06")
        self.assertEqual(recognizer.finalize(None, "five pesos"), "five pesos")
        recognizer.verify.assert_not_called()
        for alternative in ("06", "5", "005", "05 code 50"):
            recognizer.verify.return_value = "Ang code ay " + alternative
            self.assertEqual(recognizer.finalize(None, "ang code five"), "ang code five")


class CaptionTests(unittest.TestCase):
    def setUp(self):
        self.decode = Mock(return_value="  ready   na  ")
        self.asr = Captioner(self.decode, detector=lambda frame: float(frame[0] > 0))
        self.voice = np.ones(FRAME, "f")
        self.silence = np.zeros(FRAME, "f")

    def test_no_output_on_silence_or_brief_noise(self):
        noise = np.tile(np.concatenate((self.voice, self.silence)), 20)
        self.assertEqual(list(self.asr.push(noise)), [])
        self.assertEqual(list(self.asr.finish()), [])
        self.decode.assert_not_called()

    def test_irregular_blocks_and_pause(self):
        sound = np.concatenate((np.tile(self.voice, 60), np.tile(self.silence, 17)))
        events = []
        for i in range(0, len(sound), 733):
            events.extend(self.asr.push(sound[i:i+733]))
        self.assertTrue(any(not event.final for event in events))
        self.assertEqual([e for e in events if e.final], [Caption("ready na", True, 60 * FRAME / RATE)])
        self.assertEqual(list(self.asr.finish()), [])

    def test_stop_drains_partial_frame(self):
        audio = np.ones(7 * FRAME + 123, "f")
        self.assertEqual(list(self.asr.push(audio)), [])
        self.assertEqual(len(list(self.asr.finish())), 1)
        self.assertEqual(self.decode.call_args.args[0].sum(), len(audio))
        self.assertEqual(list(self.asr.finish()), [])

    def test_continuous_speech_is_bounded_and_preserves_frames(self):
        audio = np.linspace(0.01, 1, 520 * FRAME, dtype="f")
        events = list(self.asr.push(audio, previews=False)) + list(self.asr.finish())
        self.assertTrue(all(e.final for e in events))
        decoded = [call.args[0] for call in self.decode.call_args_list]
        self.assertLessEqual(max(map(len, decoded)), self.asr.MAX_FRAMES * FRAME)
        np.testing.assert_array_equal(np.concatenate(decoded), audio)

    def test_bad_audio_is_rejected(self):
        for data in (np.array([np.nan]), np.ones((3, 2))):
            with self.assertRaises(ValueError):
                list(self.asr.push(data))

    @unittest.skipUnless(all(path.is_file() for path in audio_sources.SAMPLES), "Requires FilSwitch audio")
    def test_local_voice_detector(self):
        # Exercise the installed Silero weights and a real FilSwitch recording.
        engine = Captioner(self.decode)
        audio = audio_sources.sample_audio()
        events = list(engine.push(audio, previews=False)) + list(engine.finish())
        self.assertEqual(len(events), 2)
        self.assertTrue(all(e.final for e in events))


class AudioTests(unittest.TestCase):
    def test_capture_resamples_and_flushes_at_stop(self):
        stop = Event()
        stream = Mock(active=True)
        stream.__enter__ = Mock(return_value=stream)
        stream.__exit__ = Mock(return_value=False)

        def open_input(**kwargs):
            block = np.zeros((1440, 1), "f")
            for i in range(10):
                kwargs["callback"](block, 1440, None, SimpleNamespace(input_overflow=False))
            return stream

        with patch.object(audio_sources, "sd") as sd:
            sd.query_devices.return_value = {"default_samplerate": 48000, "hostapi": 0}
            sd.query_hostapis.return_value = {"name": "Windows WASAPI"}
            sd.InputStream.side_effect = open_input
            source = audio_sources.microphone(2, stop)
            sd.InputStream.assert_not_called()
            first, _ = next(source)
            stop.set()
            remaining = list(source)
            self.assertEqual(len(first) + sum(len(x) for x, _ in remaining), 4800)
            stream.__exit__.assert_called_once()

    def test_sample_stops_and_releases_output(self):
        with patch.object(audio_sources, "sd") as sd:
            stop = Event()
            data = audio_sources.replay(np.zeros(RATE, "f"), stop)
            next(data)
            stop.set()
            self.assertEqual(list(data), [])
            sd.play.assert_called_once()
            sd.stop.assert_called_once()
            sd.InputStream.assert_not_called()


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_draft_replacement_and_clear(self):
        with patch("captions.microphones", return_value=[(3, "Test mic")]), patch.object(Loader, "start"):
            window = Window()
        window.setAttribute(Qt.WA_DontShowOnScreen)
        self.addCleanup(window.close)
        window.loaded(lambda x: "test")
        window.caption(Caption("hello", True, 1))
        window.caption(Caption("ready", False, 2))
        window.caption(Caption("ready na", False, 3))
        self.assertEqual(window.text.toPlainText(), "hello\nready na")
        window.caption(Caption("ready na ako", True, 4))
        self.assertEqual(window.text.toPlainText(), "hello\nready na ako")
        window.clear.click()
        self.assertEqual(window.text.toPlainText(), "")
        self.assertTrue(window.action.isEnabled())

    @patch("captions.SAMPLES", [Path(__file__)])
    def test_no_mic_still_allows_sample(self):
        with patch("captions.microphones", return_value=[]), patch.object(Loader, "start"):
            window = Window()
        self.addCleanup(window.close)
        window.loaded(lambda x: "test")
        self.assertFalse(window.action.isEnabled())
        self.assertFalse(window.play.isHidden())

    @patch("captions.SAMPLES", [Path(__file__).parent])
    def test_missing_sample_allows_microphone(self):
        with patch("captions.microphones", return_value=[(3, "Test mic")]), patch.object(Loader, "start"):
            window = Window()
        self.addCleanup(window.close)
        window.loaded(lambda x: "test")
        self.assertTrue(window.action.isEnabled())
        self.assertTrue(window.play.isHidden())

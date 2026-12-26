import unittest

import numpy as np

from benchmark import DATA, Clip, evaluate, filswitch, giga_phl, normalize, sample, score, summarize


class Metrics(unittest.TestCase):
    def test_mixed_text(self):
        self.assertEqual(normalize("I-check n'yo ‘yung PIÑATA, please!"),
                         "i check nyo yung piñata please")
        self.assertEqual(score("i-check", "I check!")["wer"], 0)

    def test_missing_and_added_words(self):
        self.assertEqual(score("okay na", "")["deletions"], 2)
        self.assertEqual(score("okay na", "okay na po")["insertions"], 1)
        with self.assertRaises(ValueError):
            score("...", "hello")

    def test_aggregate_uses_total_words_and_duration(self):
        rows = [
            dict(score("yes", "no"), audio_s=1, inference_s=1),
            dict(score("tapos na po", "tapos na po"), audio_s=4, inference_s=1),
        ]
        stats = summarize(rows)
        self.assertEqual(stats["wer"], 0.25)
        self.assertEqual(stats["rtf"], 0.4)
        self.assertEqual(stats["substitutions"], 1)

    def test_audio_only(self):
        clip = Clip("test", "send mo", np.zeros(16000, dtype=np.float32))

        def mock_asr(audio):
            self.assertIs(audio, clip.audio)
            return "Send mo!"

        row, = evaluate(mock_asr, [clip])
        self.assertEqual(row["audio_s"], 1)
        self.assertEqual(row["wer"], 0)

    def test_repeatable_sample_without_replacement(self):
        first = sample(range(100), 5, 42)
        self.assertEqual(first, sample(range(100), 6, 42)[:5])
        self.assertEqual(len(set(first)), 5)
        for count in [0, 101]:
            with self.assertRaises(ValueError):
                sample(range(100), count, 42)


class LocalAudio(unittest.TestCase):
    @unittest.skipUnless((DATA / "taglish/FilSwitch/test/metadata.csv").is_file(), "Requires FilSwitch")
    def test_filswitch(self):
        clips = filswitch(3, 42)
        self.assertEqual(len({clip.id for clip in clips}), 3)
        self.assertTrue(all(clip.reference and clip.audio.size for clip in clips))

    @unittest.skipUnless(any((DATA / "evaluation/gigaspeechbench-PHL/test").glob("*.tar")), "Requires GigaSpeechBench")
    def test_giga(self):
        clips = giga_phl(5, 42)
        self.assertEqual(len({clip.id.rsplit("#", 2)[0] for clip in clips}), 5)
        for clip in clips:
            _, start, end = clip.id.rsplit("#", 2)
            self.assertEqual(len(clip.audio), round((float(end) - float(start)) * 16000))
            self.assertTrue(clip.reference)

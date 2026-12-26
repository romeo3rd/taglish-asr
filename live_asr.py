"""Offline, incremental Taglish captions from mono 16 kHz float32 audio."""

from collections import deque
from dataclasses import dataclass
from importlib.metadata import distribution
import logging
import os
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
RATE = 16_000
FRAME = 512  # 32 ms, the input size expected by Silero's 16 kHz model


def load_recognizer():
    """The same CPU model as the pilot. Load it once, with network access disabled."""
    models = ROOT / "models"
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(models / "hub"),
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    import torch
    from sea_asr import SeaASR

    torch.set_num_threads(4)
    model = SeaASR.from_pretrained(str(models / "sea-asr-ph"), device="cpu")
    model.transcribe(np.zeros(RATE, dtype="float32"))  # Warm up before opening a mic.
    from taglish_decoder import transcribe_phrase, word_scores

    if not word_scores():
        return Recognizer(model.transcribe)
    return Recognizer(model.transcribe, lambda audio: transcribe_phrase(model, audio))


_DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
_NUMBER = r"(?:" + "|".join(_DIGITS) + r"|[0-9]+)\b"
_CODE = re.compile(rf"\bcode\s+(?:ay\s+)?(?P<number>{_NUMBER}(?:\s+{_NUMBER})*)", re.I)


def code_digits(match):
    return "".join(_DIGITS.get(word, word) for word in match["number"].lower().split())


class Recognizer:
    def __init__(self, transcribe, decode_phrase=None):
        self.raw = transcribe
        self.decode_phrase = decode_phrase or transcribe
        self.verify = None

    def __call__(self, audio):
        return self.raw(audio)

    def finalize(self, audio, text):
        # Require agreement on every nonzero digit and a single unambiguous code.
        codes = list(_CODE.finditer(text))
        if len(codes) != 1:
            return text
        try:
            if self.verify is None:
                from benchmark import load_model
                self.verify = load_model("small", 4, "tl")
            alternatives = list(_CODE.finditer(self.verify(audio)))
        except Exception:
            logging.exception("Code verification failed, keeping original caption")
            return text
        if len(alternatives) != 1:
            return text
        code = codes[0]
        original = code_digits(code)
        candidate = code_digits(alternatives[0])
        if len(candidate) != len(original) + 1:
            return text
        if not any(candidate[:i] + candidate[i+1:] == original
                   for i, digit in enumerate(candidate) if digit == "0"):
            return text
        return text[:code.start("number")] + candidate + text[code.end("number"):]


class VoiceDetector:
    """Stateful Silero VAD from the installed faster-whisper package."""

    def __init__(self):
        import onnxruntime as ort

        path = distribution("faster-whisper").locate_file("faster_whisper/assets/silero_vad_v6.onnx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros_like(self.h)
        self.context = np.zeros(64, dtype=np.float32)

    def __call__(self, frame):
        audio = np.concatenate((self.context, frame))[None, :]
        prob, self.h, self.c = self.session.run(None, {"input": audio, "h": self.h, "c": self.c})
        self.context = frame[-64:].copy()
        return float(prob[0])


@dataclass(frozen=True)
class Caption:
    text: str
    final: bool
    end_s: float  # Last detected speech, relative to the start of this stream


class Captioner:
    """Re-decode a short moving phrase. Replace drafts, append only finals."""

    PREVIEW = 16
    PAUSE = 16
    MAX_FRAMES = 240
    LOOKBACK = 48

    def __init__(self, transcribe, detector=None):
        self.transcribe = transcribe
        self.detector = detector if detector is not None else VoiceDetector()
        self.lead = deque(maxlen=10)
        self.pending = np.empty(0, dtype=np.float32)
        self.frames = []
        self.clock = self.quiet = self.onset = 0
        self.next_preview = self.PREVIEW

    def _decode(self, count, final):
        data = np.concatenate(self.frames[:count])
        end = self.clock - max(self.quiet, len(self.frames) - count)
        if final and isinstance(self.transcribe, Recognizer):
            text = self.transcribe.decode_phrase(data).strip()
            text = self.transcribe.finalize(data, text)
        else:
            text = self.transcribe(data).strip()
        return Caption(" ".join(text.split()), final, end * FRAME / RATE)

    def _commit(self):
        result = self._decode(len(self.frames), True)
        self.frames.clear()
        self.onset = self.quiet = 0
        self.next_preview = self.PREVIEW
        return result

    def _step(self, frame, previews):
        self.clock += 1
        probability = self.detector(frame)
        if not self.frames:
            self.lead.append(frame)
            self.onset = self.onset + 1 if probability >= 0.5 else 0
            if self.onset >= 2:
                self.frames.extend(self.lead)
                self.lead.clear()
                self.next_preview = len(self.frames) + self.PREVIEW
            return None

        self.frames.append(frame)
        self.quiet = self.quiet + 1 if probability < 0.35 else 0
        if self.quiet >= self.PAUSE:
            return self._commit()

        if len(self.frames) >= self.MAX_FRAMES:
            # Use the quietest short gap and keep every frame after the cut.
            # Avoid a hard split at the newest word in a continuous utterance.
            lo = len(self.frames) - self.LOOKBACK
            energy = [float(f @ f) for f in self.frames[lo:-8]]
            cut = lo + int(np.argmin(np.convolve(energy, [1, 1, 1], "valid"))) + 2
            result = self._decode(cut, True)
            self.frames = self.frames[cut:]
            self.quiet = min(self.quiet, len(self.frames))
            self.next_preview = max(self.PREVIEW, len(self.frames) + 1)
            return result

        if previews and len(self.frames) >= self.next_preview and self.quiet < 6:
            self.next_preview = len(self.frames) + self.PREVIEW + len(self.frames) // 12
            return self._decode(len(self.frames), False)
        return None

    def push(self, samples, *, previews=True):
        """Yield caption updates for any sized block. Skip drafts if input backs up."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError("Expected finite mono audio")
        data = np.concatenate((self.pending, samples))
        stop = len(data) // FRAME * FRAME
        self.pending = data[stop:].copy()
        for pos in range(0, stop, FRAME):
            event = self._step(data[pos:pos + FRAME], previews)
            if event is not None:
                yield event

    def finish(self):
        """Flush the last phrase at a manual stop, including an incomplete frame."""
        if len(self.pending):
            yield from self.push(np.zeros(FRAME - len(self.pending), dtype="f"), previews=False)
        if self.frames:
            # Very short speech at the start of a session can be under the model minimum.
            while len(self.frames) < 5:
                self.frames.append(np.zeros(FRAME, dtype="f"))
            yield self._commit()
        self.lead.clear()
        self.onset = 0

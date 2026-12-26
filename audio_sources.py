"""Audio sources for the desktop app. No device is opened on import."""

from queue import Empty, Full, Queue
from time import monotonic

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr

from live_asr import RATE, ROOT


def microphones():
    """Use the Windows shared-mode devices, default first, without duplicate APIs."""
    devices = sd.query_devices()
    apis = sd.query_hostapis()
    for api in sorted(apis, key=lambda x: x["name"] != "Windows WASAPI"):
        inputs = [i for i in api["devices"] if devices[i]["max_input_channels"]]
        if inputs:
            inputs.sort(key=lambda i: i != api["default_input_device"])
            return [(i, devices[i]["name"]) for i in inputs]
    return []


def microphone(device, stop):
    """Capture off the UI thread. Never block PortAudio on speech recognition."""
    info = sd.query_devices(device, "input")
    rate = int(info["default_samplerate"])
    wasapi = sd.query_hostapis(info["hostapi"])["name"] == "Windows WASAPI"
    settings = sd.WasapiSettings(auto_convert=True) if wasapi else None
    resampler = soxr.ResampleStream(rate, RATE, 1, quality="MQ") if rate != RATE else None
    blocks = Queue(maxsize=100)  # Roughly three seconds of audio on a slow CPU.
    failure = []

    def callback(data, frames, timing, status):
        if stop.is_set():
            raise sd.CallbackAbort
        try:
            if status.input_overflow:
                raise Full
            blocks.put_nowait(data[:, 0].copy())
        except Full:
            failure.append("Audio fell behind. Close busy apps and start listening again.")
            raise sd.CallbackAbort

    with sd.InputStream(device=device, channels=1, samplerate=rate, dtype="float32", extra_settings=settings,
                        blocksize=round(rate * 0.03), callback=callback) as stream:
        while not stop.is_set() or not blocks.empty():
            if failure:
                raise RuntimeError(failure[0])
            try:
                block = blocks.get(timeout=0.15)
            except Empty:
                if not stream.active and not stop.is_set():
                    raise RuntimeError("Microphone disconnected. Check your input and restart the app.")
                continue
            data = resampler.resample_chunk(block) if resampler else block
            if data.size:
                yield data, blocks.qsize() < 5 and not stop.is_set()
    if resampler:
        tail = resampler.resample_chunk(np.empty(0, dtype="f"), last=True)
        if tail.size:
            yield tail, False


SAMPLE_FOLDER = ROOT / "datasets/taglish/FilSwitch/test"
SAMPLES = tuple(SAMPLE_FOLDER / f"{name}.flac" for name in (
    "f2b6e539-d42a-41b5-9e48-c1933b5fd3a4", "7d960723-823a-401a-b8f7-88629d297b2e",
))


def sample_audio():
    clips = []
    for path in SAMPLES:
        data, rate = sf.read(path, dtype="float32")
        if rate != RATE or data.ndim != 1:
            raise ValueError("Unexpected sample format")
        clips.extend((data, np.zeros(RATE, "f")))
    return np.concatenate(clips)


def replay(audio, stop, *, audible=True):
    """Feed PCM at wall-clock speed, with playback only on an explicit sample request."""
    if stop.is_set():
        return
    if audible:
        sd.play(audio, RATE, blocking=False)
    try:
        started = monotonic()
        for pos in range(0, len(audio), 512):
            block = audio[pos:pos + 512]
            due = started + (pos + len(block)) / RATE
            if stop.wait(max(0, due - monotonic())):
                break
            yield block, monotonic() - due < 0.15
    finally:
        if audible:
            sd.stop()

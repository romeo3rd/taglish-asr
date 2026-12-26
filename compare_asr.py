"""Compare live segmentation with whole-clip recognition on the same local audio."""

import argparse
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np
import soundfile as sf
import soxr

from audio_sources import microphone, microphones
from live_asr import Captioner, RATE, ROOT, load_recognizer


def record():
    devices = microphones()
    if not devices:
        raise RuntimeError("No microphone detected. Connect one and try again.")
    for number, (_, name) in enumerate(devices, 1):
        print(number, name)
    print("This test saves 8 seconds of microphone audio locally in results.")
    print("Say: Ang code ay zero five, tapos pindutin mo yung green button.")
    choice = input("Enter microphone number or press Enter for 1. Wait for GO: ")
    index = int(choice.strip() or "1")
    if not 1 <= index <= len(devices):
        raise ValueError("Invalid microphone number")
    stop = Event()
    source = microphone(devices[index - 1][0], stop)
    blocks = []
    count = 0
    try:
        for block, _ in source:
            if not blocks:
                print("GO - recording for 8 seconds", flush=True)
            blocks.append(block)
            count += len(block)
            if count >= 8 * RATE:
                break
    finally:
        stop.set()
        source.close()
    print("Recording stopped.")
    return np.concatenate(blocks)[:8 * RATE]


def compare(audio, transcribe):
    engine = Captioner(transcribe)
    lines = ["Live captions:"]
    for start in range(0, len(audio), 480):
        for event in engine.push(audio[start:start + 480]):
            if event.final:
                lines.append(event.text)
    lines.extend(event.text for event in engine.finish() if event.final)
    if len(lines) == 1:
        lines.append("[no speech detected]")
    lines.extend(["", "Whole recording:", transcribe(audio).strip()])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="Use an existing audio file instead of recording")
    args = parser.parse_args()
    if args.file:
        samples, rate = sf.read(args.file, dtype="float32", always_2d=True)
        audio = samples.mean(axis=1)
        if rate != RATE:
            audio = soxr.resample(audio, rate, RATE)
    else:
        audio = record()
    if not audio.size:
        raise ValueError("Empty recording")
    folder = ROOT / "results" / datetime.now().strftime("comparison-%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    sf.write(folder / "audio.wav", audio, RATE, subtype="FLOAT")
    print("Saved audio in", folder, flush=True)
    print("Loading SEA-ASR-PH and comparing both paths...", flush=True)
    report = compare(audio, load_recognizer())
    (folder / "comparison.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

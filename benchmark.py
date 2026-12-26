"""Compare local ASR models on identical held-out audio without uploading it."""

import argparse
import csv
import gc
import json
import os
import random
import re
import tarfile
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import jiwer
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
MODELS = ROOT / "models"
RATE = 16_000
MODEL_NAMES = ("base", "small", "sea-asr-ph")
DATASETS = ("filswitch", "giga-phl")


@dataclass
class Clip:
    id: str
    reference: str
    audio: np.ndarray


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub("['’‘]", "", text)
    return " ".join(re.findall(r"[^\W_]+", text))


def score(reference, prediction):
    ref, hyp = normalize(reference), normalize(prediction)
    if not ref:
        raise ValueError("Empty normalized reference")
    result = jiwer.process_words(ref, hyp)
    return dict(words=len(ref.split()), substitutions=result.substitutions,
                deletions=result.deletions, insertions=result.insertions, wer=result.wer)


def summarize(rows):
    sums = {k: sum(r[k] for r in rows) for k in
            ("words", "substitutions", "deletions", "insertions", "audio_s", "inference_s")}
    errors = sums["substitutions"] + sums["deletions"] + sums["insertions"]
    return dict(clips=len(rows), **sums, wer=errors / sums["words"],
                rtf=sums["inference_s"] / sums["audio_s"])


def sample(items, limit, seed):
    if not 1 <= limit <= len(items):
        raise ValueError(f"Request between 1 and {len(items)} clips for this dataset")
    items = list(items)
    random.Random(seed).shuffle(items)
    return items[:limit]


def read_clip(source, identifier, text, start=0, frames=-1):
    audio, rate = sf.read(source, start=start, frames=frames, dtype="float32")
    if rate != RATE or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Expected valid mono 16 kHz audio for {identifier}")
    if frames > 0 and len(audio) != frames:
        raise ValueError(f"Incomplete segment {identifier}")
    return Clip(identifier, text, audio)


def filswitch(limit, seed):
    folder = DATA / "taglish/FilSwitch/test"
    with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = sample(list(csv.DictReader(file)), limit, seed)
    return [read_clip(folder / row["file_name"], row["uuid"], row["text"]) for row in rows]


def giga_phl(limit, seed):
    """Pick at most one 4–12 second segment per recording, without unpacking the archives."""
    folder = DATA / "evaluation/gigaspeechbench-PHL/test"
    candidates = []
    for path in sorted(folder.glob("*.tar")):
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if not member.name.endswith(".json"):
                    continue
                with archive.extractfile(member) as file:
                    recording = json.load(file)
                segments = [s for s in recording["segments"]
                            if 4 <= float(s["end_time"]) - float(s["begin_time"]) <= 12
                            and normalize(s["text"])]
                if segments:
                    choice = random.Random(f"{seed}:{recording['aid']}").choice(segments)
                    candidates.append((path, member.name[:-5] + ".wav", choice))
    chosen = sample(candidates, limit, seed)
    clips = {}
    for path in sorted({p for p, _, _ in chosen}):
        with tarfile.open(path, "r:") as archive:
            for p, name, s in chosen:
                if p != path:
                    continue
                start = round(float(s["begin_time"]) * RATE)
                end = round(float(s["end_time"]) * RATE)
                with archive.extractfile(name) as audio:
                    clips[s["sid"]] = read_clip(audio, s["sid"], s["text"], start, end - start)
    return [clips[s["sid"]] for _, _, s in chosen]


def load_model(name, threads, language):
    if name in ("sea-asr-ph", "taglish"):
        import torch
        from sea_asr import SeaASR

        torch.set_num_threads(threads)
        model = SeaASR.from_pretrained(str(MODELS / "sea-asr-ph"), device="cpu")
        if name == "sea-asr-ph":
            return model.transcribe

        from sea_asr.audio import split_long
        from taglish_decoder import transcribe_phrase, word_scores

        if not word_scores():
            raise FileNotFoundError("Taglish decoding requires FilSwitch train/metadata.csv")

        def decode(audio):
            return " ".join(transcribe_phrase(model, part) for _, part in split_long(audio))

        return decode

    from faster_whisper import WhisperModel

    model = WhisperModel(str(MODELS / f"faster-whisper-{name}"), device="cpu",
                         compute_type="int8", cpu_threads=threads, local_files_only=True)

    def transcribe(audio):
        segments, _ = model.transcribe(
            audio, language=None if language == "auto" else language, task="transcribe",
            beam_size=1, temperature=0.0, without_timestamps=True, condition_on_previous_text=False,
        )
        # Inference happens as the generator is consumed.
        return "".join(seg.text for seg in segments).strip()

    return transcribe


def evaluate(transcribe, clips):
    rows = []
    for clip in clips:
        start = perf_counter()
        prediction = transcribe(clip.audio)
        elapsed = perf_counter() - start
        rows.append(dict(id=clip.id, reference=clip.reference, prediction=prediction,
                         audio_s=len(clip.audio) / RATE, inference_s=elapsed,
                         **score(clip.reference, prediction)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=(*MODEL_NAMES, "taglish"), default=MODEL_NAMES)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--limit", type=int, default=32, help="Clips per dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--language", choices=["tl", "auto"], default="tl", help="Whisper only")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(MODELS / "hub"),
                      HF_HUB_DISABLE_TELEMETRY="1", PYTHONUTF8="1")
    loaders = {"filswitch": filswitch, "giga-phl": giga_phl}
    sets = {key: loaders[key](args.limit, args.seed) for key in args.datasets}
    dest = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print(f"Saving results in {dest}", flush=True)
    report = {"settings": vars(args), "results": {}}
    for model in args.models:
        print(f"Loading {model} on CPU", flush=True)
        transcribe = load_model(model, args.threads, args.language)
        transcribe(next(iter(sets.values()))[0].audio)  # Untimed warm-up.
        for dataset, clips in sets.items():
            rows = evaluate(transcribe, clips)
            stats = summarize(rows)
            print(f"{model} / {dataset}: {len(rows)} clips, WER {stats['wer']:.2%}, "
                  f"real-time factor {stats['rtf']:.3f}", flush=True)
            key = f"{model}_{dataset}"
            report["results"][key] = stats
            (dest / f"{key}.json").write_text(
                json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
            (dest / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        del transcribe
        gc.collect()


if __name__ == "__main__":
    main()

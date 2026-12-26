"""Local CTC prefix search with a word-frequency model for finalized captions."""

from collections import Counter
import csv
from functools import lru_cache
from heapq import nlargest
from math import exp, log1p
from pathlib import Path


@lru_cache(maxsize=1)
def word_scores():
    from benchmark import normalize

    path = Path(__file__).resolve().parent / "datasets/taglish/FilSwitch/train/metadata.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        counts = Counter(word for row in csv.DictReader(file)
                         for word in normalize(row["text"]).split())
    # Cap frequent words so they cannot dominate the acoustic evidence.
    return {word: 1.5 * log1p(min(count, 10)) for word, count in counts.items()}


def search(frames, scores, width=6):
    # Each prefix has two masses: paths ending in blank and in speech.
    beam = {(): (1.0, 0.0)}
    words = {(): ""}
    for frame in frames:
        candidates = {}
        for prefix, (blank, spoken) in beam.items():
            total = blank + spoken
            for unit, probability, piece in frame:
                if unit == 0:
                    candidates.setdefault(prefix, [0., 0.])[0] += total * probability
                    continue
                mass = total
                if prefix and prefix[-1] == unit:
                    # A repeated unit produces another token only after a blank.
                    candidates.setdefault(prefix, [0., 0.])[1] += spoken * probability
                    mass = blank
                if not mass:
                    continue
                extended = prefix + (unit,)
                if piece.startswith("▁"):
                    words[extended] = piece[1:]
                    mass *= exp(scores.get(words[prefix], 0.) - 2.5)
                else:
                    words[extended] = words[prefix] + piece
                candidates.setdefault(extended, [0., 0.])[1] += mass * probability

        best = nlargest(width, candidates, key=lambda key: sum(candidates[key]))
        scale = sum(candidates[best[0]])
        beam = {key: (candidates[key][0] / scale, candidates[key][1] / scale)
                for key in best}
        words = {key: words[key] for key in best}

    return max(beam, key=lambda key: sum(beam[key]) * exp(scores.get(words[key], 0.)))


def transcribe_phrase(model, audio):
    """One mono CPU phrase, bounded by the captioner's 7.68 second limit."""
    import torch

    with torch.no_grad():
        features, mask = model.frontend(torch.from_numpy(audio[None, :]), torch.tensor([len(audio)]))
        logits, lengths = model.model(features, mask)
        values, indices = logits[0, :int(lengths[0])].topk(8)
    frames = []
    for row, ids in zip(values.tolist(), indices.tolist()):
        frames.append([(unit, exp(value - row[0]), model.decoder.piece(unit) if unit >= 2 else "")
                       for value, unit in zip(row, ids) if value >= row[0] - 5])
    return model.decoder.text(search(frames, word_scores()))

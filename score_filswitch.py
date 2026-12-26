"""Re-score saved FilSwitch predictions with the authors' digit-aware evaluator."""

import argparse
import hashlib
import json
from pathlib import Path

SCORER = Path(__file__).resolve().parent / "scorers/filswitch_eval.py"
SHA256 = "15c4f6db02b6be1a889432ddb69de3e8252e12c13022c5bfca8d1f9189ab3b2d"


def rescore(folder):
    if not SCORER.exists() or hashlib.sha256(SCORER.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("Restore the pinned FilSwitch evaluator as documented in README.md.")
    from scorers.filswitch_eval import wer

    scores = {}
    references = None
    for file in sorted(folder.glob("*_filswitch.json")):
        rows = json.loads(file.read_bytes())
        current = [(r["id"], r["reference"]) for r in rows]
        if references is not None and current != references:
            raise ValueError("The models did not use the same clips and references.")
        references = current
        scores[file.stem.removesuffix("_filswitch")] = wer(
            [r["reference"] for r in rows], [r["prediction"] for r in rows]
        )
    if not scores:
        raise ValueError(f"No FilSwitch predictions found in {folder}")
    result = dict(clips=len(references), scorer_sha256=SHA256, word_error_rates=scores)
    (folder / "filswitch_scores.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="One benchmark results folder")
    for model, rate in rescore(parser.parse_args().folder).items():
        print(f"{model}: {rate:.2%} WER")

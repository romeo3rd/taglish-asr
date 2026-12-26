"""Optional, only for restoring the pinned weights on a fresh installation."""

from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = Path(__file__).resolve().parent / "models"
REVISIONS = {
    "Systran/faster-whisper-base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    "Systran/faster-whisper-small": "536b0662742c02347bc0e980a01041f333bce120",
    "PixelML/sea-asr-ph": "b5147fd53ed19fc8b32cbea28768fc9d36a54878",
    "google/embeddinggemma-2": "914f7f89142e33e77833254d9c9b90c3cef7303b",
}


def main():
    for repo, revision in REVISIONS.items():
        if repo == "google/embeddinggemma-2":
            # SEA-ASR asks Transformers for this exact encoder revision by Hub ID.
            snapshot_download(repo, revision=revision, cache_dir=MODELS / "hub")
        else:
            snapshot_download(repo, revision=revision, local_dir=MODELS / repo.split("/")[1])


if __name__ == "__main__":
    main()

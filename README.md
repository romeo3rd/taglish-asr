# Taglish Captions

Live microphone captions for people who switch between Tagalog and English mid-sentence. Runs on a Windows CPU and works offline after setup.

## Setup

From the project folder in PowerShell, using 64-bit Python 3.14:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fetch_models.py
```

The first download takes about 2.6 GB for model files. [fetch_models.py](fetch_models.py) pins the revisions of [SEA-ASR-PH](https://huggingface.co/PixelML/sea-asr-ph), its [encoder](https://huggingface.co/google/embeddinggemma-2), and [Whisper Base](https://huggingface.co/Systran/faster-whisper-base) and [Small](https://huggingface.co/Systran/faster-whisper-small).

## Live captions

Double-click **Start Captions.cmd**. When the status reads **Ready**, select a microphone and click **Start listening**. Drafts appear in green. Finished phrases turn white after about half a second of silence plus decoding time.

**Ctrl+Space** toggles listening while the window has focus. **Pin** keeps the window on top. Stop listening before clearing the transcript. **Copy** puts the text on the clipboard.

The app listens to the selected microphone and keeps captions in memory. For startup errors, run `.\.venv\Scripts\python.exe -X utf8 captions.py` to see the traceback.

### Compare a recording

**Compare Captions.cmd** records eight seconds from the selected microphone. You can also pass an existing file:

```powershell
.\.venv\Scripts\python.exe compare_asr.py recording.wav
```

Both options save a mono WAV and two transcripts under `results/`. The live path splits speech at pauses and checks spoken codes with Whisper Small. The whole-file path runs SEA-ASR-PH directly. A difference can come from segmentation or decoding.

## Decoding

[Silero VAD](https://github.com/snakers4/silero-vad) detects speech in 32 ms frames. [live_asr.py](live_asr.py) updates drafts every 0.5–1.1 seconds and looks for a quiet point to split speech after 7.68 seconds. A cut can land inside a word.

To enable the optional Taglish decoder, place the [FilSwitch](https://huggingface.co/datasets/qwerttyuiiop/FilSwitch/tree/e1a2e42988994557f700a33122e0d99c623555d3) training CSV at `datasets/taglish/FilSwitch/train/metadata.csv` and restart the app. [taglish_decoder.py](taglish_decoder.py) uses the transcript word counts to rank six candidate token sequences for each final phrase. Drafts and installations without the CSV use greedy decoding.

For phrases such as “ang code ay five,” Whisper Small can restore a missing zero when both recognizers agree on the other digits. Check numbers against the audio before relying on them.

## Evaluation

Run `.\.venv\Scripts\python.exe -m unittest discover` for the test suite. Audio integration tests run when their datasets are present.

The benchmark reads the original files in these locations:

| Dataset | Local path | Files |
| --- | --- | --- |
| [FilSwitch](https://huggingface.co/datasets/qwerttyuiiop/FilSwitch) | `datasets/taglish/FilSwitch/test/` | `metadata.csv` and FLAC clips |
| [GigaSpeechBench PHL](https://huggingface.co/datasets/speechcolab/GigaSpeechBench/tree/55ce5222f21f314759f5bfe8212eff34cd730aa2/Low-Resource-Languages/data/PHL/test) | `datasets/evaluation/gigaspeechbench-PHL/test/` | Original TAR archives |

The **Play sample** button appears when the two FilSwitch clips listed in [audio_sources.py](audio_sources.py) are available.

```powershell
.\.venv\Scripts\python.exe benchmark.py --models sea-asr-ph taglish --datasets filswitch --limit 64 --seed 42
.\.venv\Scripts\python.exe benchmark.py --models sea-asr-ph taglish --datasets giga-phl --limit 48 --seed 42
```

The local decoder comparison used whole clips and the same acoustic predictions for both decoders. Word error rate counts substitutions, deletions and insertions per reference word after case and punctuation normalization.

| Sample | Greedy | Taglish decoder |
| --- | ---: | ---: |
| FilSwitch, 64 clips | 19.0% | 18.4% |
| GigaSpeechBench PHL, 48 clips | 27.5% | 27.2% |

The decoder made fewer substitutions and inserted more words on both samples. These results cover recorded speech. Live microphone accuracy also depends on the speaker, room and phrase boundaries.

Each benchmark run writes the settings, timing, scores, references and predictions to a new folder under `results/`. To compare Whisper models, use `--models base small` with `--language tl` or `--language auto`.

### Optional FilSwitch scoring

To score spoken and written numbers using the [FilSwitch evaluator](https://huggingface.co/datasets/qwerttyuiiop/FilSwitch/blob/e1a2e42988994557f700a33122e0d99c623555d3/eval_script.py), run the following and replace `RUN_FOLDER` with the benchmark folder name. The wrapper verifies the evaluator's SHA-256 before import.

```powershell
New-Item -ItemType Directory -Path scorers -Force
curl.exe -fsSL https://huggingface.co/datasets/qwerttyuiiop/FilSwitch/raw/e1a2e42988994557f700a33122e0d99c623555d3/eval_script.py -o scorers/filswitch_eval.py
.\.venv\Scripts\python.exe score_filswitch.py results\RUN_FOLDER
```

## Dataset downloads

Download each dataset into the listed folder. Extract the [Filipino archive](https://storage.googleapis.com/xtreme_translations/FLEURS102/fil_ph.tar.gz) for FLEURS.

- [FilSwitch](https://huggingface.co/datasets/qwerttyuiiop/FilSwitch/tree/e1a2e42988994557f700a33122e0d99c623555d3) in datasets/taglish/FilSwitch/
- [GigaSpeechBench PHL](https://huggingface.co/datasets/speechcolab/GigaSpeechBench/tree/55ce5222f21f314759f5bfe8212eff34cd730aa2/Low-Resource-Languages/data/PHL/test) in datasets/evaluation/gigaspeechbench-PHL/test/
- [FLEURS Filipino](https://huggingface.co/datasets/google/fleurs/tree/main/data/fil_ph) in datasets/filipino/fleurs-fil_ph/
- [Silencio Filipino](https://huggingface.co/datasets/SilencioNetwork/tagalog-filipino-speech/tree/9fd981c7c51c1406b4a6f93bab35bc090b8ab425) in datasets/research-only/silencio-filipino/
- [Filipino Speech Corpus](https://huggingface.co/datasets/sapinsapin/filipinospeechcorpus/tree/47af9485772e7b9dd68e871adc761b1b6e1a0404) in datasets/research-only/filipinospeechcorpus/
- [PixelML transcripts](https://huggingface.co/datasets/PixelML/sea-asr-ph-data/tree/fd6147cb97980e12be1199fd0cffab627c7376fd) in datasets/transcripts/sea-asr-ph-data/

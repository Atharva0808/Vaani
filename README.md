# Vaani — Hinglish & Indian-Accented Whisper LoRA ASR

End-to-end production Automatic Speech Recognition (ASR) project that fine-tunes **`openai/whisper-small` (244M params)** with **LoRA (PEFT)** to transcribe code-switched Indian **Romanized Hinglish** (e.g., *"bhai kal morning mein deployment push karna hai"*) cleanly on free-tier **Google Colab T4 (16 GB VRAM)** and serves live browser microphone + audio uploads locally on **Windows (FastAPI + Next.js)**.

---

## System Architecture

```text
                       ┌───────────────────────────────────────────────┐
                       │      Training Pipeline (Google Colab T4)      │
                       └───────────────────────────────────────────────┘
   Hugging Face Datasets
   • Oriserve/Whisper-Hindi2Hinglish-Prime (auto-fallback)
   • google/fleurs (hi_in + en_in, open)
   • mozilla-foundation/common_voice_17_0 (optional HF_TOKEN)
              │
              ▼
   [ src/data_prep.py ]
   • 16 kHz mono resampling & 0.5s–30s filtering
   • Phonetic Devanagari ──► Natural Romanized Hinglish (schwa deletion)
   • SpecAugment (mask_time_prob=0.05, mask_feature_prob=0.04) + waveform aug
              │
              ▼
   [ src/train.py  /  notebooks/train_hinglish_whisper_lora.ipynb ]
   • Base: openai/whisper-small (FP16, gradient checkpointing)
   • PEFT LoRA: r=16, alpha=32, dropout=0.05 (q_proj, v_proj | optional 6-target full)
   • Seq2SeqTrainer: batch=8, grad_accum=2, lr=1e-3, warmup=100, jiwer WER
              │
              ▼  One-click zip download (~15 MB)
   [ artifacts/whisper-small-hinglish-lora/ ]
              │
              ▼
   ┌───────────────────────────────────────────────────────────────────────┐
   │                   Local Inference & Live Web Demo                     │
   │                                                                       │
   │  Next.js App Router (localhost:3000)                                  │
   │  • Live MediaRecorder Mic + Web Audio Waveform                        │
   │  • Drag-and-Drop (.wav/.mp3/.webm/.ogg/.m4a/.flac)                    │
   │  • Side-by-Side Base vs. Vaani LoRA + Word-Level Diff Highlights      │
   │                           │  POST /transcribe (multipart)             │
   │                           ▼                                           │
   │  FastAPI Backend (localhost:8000 · backend/main.py)                   │
   │  • soundfile / ffmpeg / librosa ──► 16 kHz mono PCM                   │
   │  • VaaniASR (src/inference.py): >30s overlapping chunking             │
   │  • Single-model dual pass via PEFT `disable_adapter()` (zero dup RAM) │
   └───────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```text
d:\Vaani\
├── artifacts\
│   └── whisper-small-hinglish-lora\   # Extract downloaded Colab LoRA zip here
├── backend\
│   ├── __init__.py
│   └── main.py                        # FastAPI server (/health, /transcribe, /normalize)
├── frontend\
│   ├── src\app\                       # Next.js App Router dark-mode studio UI
│   ├── src\components\                # WaveformVisualizer, AudioRecorderCard, ComparisonPanel
│   ├── src\lib\                       # Typed API client & LCS word-diff highlighter
│   └── package.json
├── notebooks\
│   └── train_hinglish_whisper_lora.ipynb  # Self-contained Colab T4 training & export notebook
├── src\
│   ├── data_prep.py                   # Dataset loader, Devanagari→Hinglish normalizer, SpecAugment
│   ├── train.py                       # Modular PEFT LoRA Seq2SeqTrainer script
│   ├── evaluate.py                    # Base vs. LoRA WER/CER/CI/latency benchmarking
│   └── inference.py                   # Fast PEFT/merged inference + >30s audio chunking
├── requirements.txt
└── README.md
```

---

## 1. Dataset Setup & Hinglish Normalization

`src/data_prep.py` (and the Colab notebook) automatically assembles an Indian-accented + Hindi/Hinglish corpus with built-in fallback:

1. **`Oriserve/Whisper-Hindi2Hinglish-Prime`** (code-switched Hinglish, loaded if accessible)
2. **`google/fleurs` (`hi_in` + `en_in`)** (completely open, zero authentication required)
3. **`mozilla-foundation/common_voice_17_0` (`hi` + Indian-accented `en`)** (unlocked automatically when `HF_TOKEN` is configured)

All Devanagari spans are converted to **clean lowercase Romanized Hinglish** using Hindi schwa-deletion rules + conversational Hinglish overrides while preserving English code-switched tokens:

| Input Transcript | Normalized Target |
| :--- | :--- |
| `भाई कल morning में deployment push करना है` | `bhai kal morning mein deployment push karna hai` |
| `आज meeting कितने बजे है?` | `aaj meeting kitne baje hai` |
| `Production server बहुत slow चल रहा है, logs check करो!` | `production server bahut slow chal raha hai logs check karo` |

---

## 2. Training on Free-Tier Google Colab T4 (16 GB VRAM)

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/train_hinglish_whisper_lora.ipynb`.
2. Switch runtime: **Runtime → Change runtime type → T4 GPU**.
3. *(Optional)* Add your Hugging Face token as a Colab Secret named `HF_TOKEN` to include gated Common Voice data, or set `"mount_google_drive": True` in Cell 2 to persist checkpoints across disconnects.
4. Click **Runtime → Run all**. The notebook runs:
   - GPU & dependency check
   - Transliteration verification, dataset ingestion & EDA plots
   - Zero-shot Base `openai/whisper-small` baseline evaluation
   - SpecAugment + LoRA (`r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"]`, `fp16=True`, `batch_size=8`, `grad_accum=2`, `max_steps=1500`)
   - Learning curves & Base vs. LoRA WER/CER/95% CI/latency benchmark
   - One-click download of `vaani-whisper-small-hinglish-lora.zip`
5. Extract the downloaded zip into your local Windows repository:

```powershell
Expand-Archive `
  -Path "$env:USERPROFILE\Downloads\vaani-whisper-small-hinglish-lora.zip" `
  -DestinationPath "d:\Vaani\artifacts\whisper-small-hinglish-lora" `
  -Force
```

---

## 3. Local Windows Setup (PowerShell)

### Backend + Python ML Environment

```powershell
cd d:\Vaani

# 1. Create and initialize a local virtual environment
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt

# (Optional) For local NVIDIA GPU inference on Windows, install CUDA PyTorch:
# .\.venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. Start the FastAPI inference server (http://localhost:8000)
.\.venv\Scripts\python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

> **Note on browser `.webm` audio:** `requirements.txt` includes `imageio-ffmpeg`, so the backend automatically finds a bundled `ffmpeg` binary on Windows even if `ffmpeg` is not installed globally on `PATH`.

### Frontend (Next.js App Router)

Open a second PowerShell terminal:

```powershell
cd d:\Vaani\frontend
npm install
npm run dev
```

Visit **[http://localhost:3000](http://localhost:3000)**, click **Record Hinglish Audio** (or drag-and-drop an audio clip), and compare **Base `openai/whisper-small`** against **Vaani (`whisper-small + LoRA`)** side-by-side.

---

## 4. CLI Training, Inference & Benchmarking (PowerShell)

```powershell
# Run modular LoRA training locally or on a cloud GPU
# Use --lora-preset default (q_proj, v_proj) or --lora-preset full (q_proj, v_proj, k_proj, out_proj, fc1, fc2)
.\.venv\Scripts\python -m src.train `
  --lora-preset default `
  --max-steps 1500 `
  --batch-size 8 `
  --grad-accum-steps 2 `
  --output-dir artifacts\whisper-small-hinglish-lora

# Run single-file CLI inference with Base comparison
.\.venv\Scripts\python -m src.inference `
  --audio path\to\hinglish_clip.wav `
  --compare-base

# Run full Base vs. Vaani LoRA benchmark (exports artifacts\eval_report.json & .md)
.\.venv\Scripts\python -m src.evaluate `
  --adapter-path artifacts\whisper-small-hinglish-lora `
  --max-samples 150
```

---

## 5. Benchmark Table Template

After running `notebooks/train_hinglish_whisper_lora.ipynb` or `python -m src.evaluate`, copy your verified metrics from `artifacts/eval_report.md` into the table below:

| Model | Target Modules | Trainable Params | WER (%) ↓ | CER (%) ↓ | Mean Latency (ms) ↓ | RTF ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Base `openai/whisper-small` (raw) | — | 0 (0.00%) | `_TBD_%` | `_TBD_%` | `_TBD_` | `_TBD_` |
| Base `openai/whisper-small` (Devanagari→Romanized) | — | 0 (0.00%) | `_TBD_%` | `_TBD_%` | `_TBD_` | `_TBD_` |
| **Vaani `whisper-small + LoRA` (r=16)** | `q_proj, v_proj` | ~1.77M (0.72%) | **`_TBD_%`** | **`_TBD_%`** | **`_TBD_`** | **`_TBD_`** |
| **Vaani `whisper-small + LoRA` (full)** | `q/k/v/out_proj, fc1, fc2` | ~7.08M (2.82%) | **`_TBD_%`** | **`_TBD_%`** | **`_TBD_`** | **`_TBD_`** |

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns backend status, device (`cuda`/`cpu`), LoRA adapter state, and `ffmpeg` availability. |
| `POST` | `/transcribe` | Multipart upload (`file`, `compare_base`, `normalize_output`, `chunk_length_s`). Returns `hinglish_transcript`, `base_whisper_transcript`, `inference_time_ms`, `audio_duration_s`, `rtf`, and `chunks_processed`. |
| `POST` | `/normalize` | JSON `{ "text": "..." }` → converts Devanagari or mixed input to clean Romanized Hinglish. |

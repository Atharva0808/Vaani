"""FastAPI inference server for Vaani (Hinglish & Indian-Accented Whisper LoRA ASR).

Start from repository root (Windows PowerShell):
    .venv\\Scripts\\python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure repo root is importable even if uvicorn is invoked from inside `backend/`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_prep import normalize_hinglish_text
from src.inference import VaaniASR, find_ffmpeg_executable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("vaani.backend")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac", ".opus", ".mp4"}

BASE_MODEL_ID = os.environ.get("VAANI_BASE_MODEL", "openai/whisper-small")
ADAPTER_PATH = os.environ.get(
    "VAANI_ADAPTER_PATH",
    str(REPO_ROOT / "artifacts" / "whisper-small-hinglish-lora"),
)
MERGE_ADAPTER = os.environ.get("VAANI_MERGE_ADAPTER", "false").lower() == "true"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "VAANI_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

_asr_engine: Optional[VaaniASR] = None
_inference_lock = threading.Lock()


def get_engine() -> VaaniASR:
    global _asr_engine
    if _asr_engine is None:
        logger.info(
            "Initializing VaaniASR (base=%s, adapter=%s, merge=%s)...",
            BASE_MODEL_ID,
            ADAPTER_PATH,
            MERGE_ADAPTER,
        )
        _asr_engine = VaaniASR(
            base_model_id=BASE_MODEL_ID,
            adapter_path=ADAPTER_PATH,
            merge_adapter=MERGE_ADAPTER,
        )
    return _asr_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload model on server startup unless explicitly deferred (useful for fast health tests)
    if os.environ.get("VAANI_LAZY_LOAD", "false").lower() != "true":
        await run_in_threadpool(get_engine)
    yield


app = FastAPI(
    title="Vaani — Hinglish Whisper LoRA ASR API",
    description=(
        "Production ASR API serving fine-tuned `openai/whisper-small` + LoRA for "
        "code-switched Romanized Hinglish and Indian-accented English transcription."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials="*" not in CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    device: str
    base_model: str
    adapter_path: str
    adapter_loaded: bool
    model_mode: str
    ffmpeg_available: bool


class TranscribeResponse(BaseModel):
    hinglish_transcript: str = Field(
        ..., description="Normalized Romanized Hinglish output from Vaani."
    )
    base_whisper_transcript: Optional[str] = Field(
        None, description="Side-by-side output from Base openai/whisper-small."
    )
    inference_time_ms: float = Field(
        ..., description="Vaani inference latency in milliseconds."
    )
    base_inference_time_ms: Optional[float] = Field(
        None, description="Base Whisper inference latency in milliseconds."
    )
    audio_duration_s: float = Field(..., description="Audio duration in seconds.")
    rtf: float = Field(..., description="Real-Time Factor (inference_time / audio_duration).")
    adapter_loaded: bool = Field(
        ..., description="True if fine-tuned LoRA weights are active; False if running in base preview mode."
    )
    device: str
    chunks_processed: int
    model_mode: str


class NormalizeRequest(BaseModel):
    text: str
    method: str = "hinglish"


class NormalizeResponse(BaseModel):
    input_text: str
    hinglish_text: str


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return runtime health, GPU/CPU device status, and LoRA adapter state."""
    ffmpeg_bin = find_ffmpeg_executable()
    if _asr_engine is None:
        return HealthResponse(
            status="starting",
            device="unknown",
            base_model=BASE_MODEL_ID,
            adapter_path=ADAPTER_PATH,
            adapter_loaded=Path(ADAPTER_PATH, "adapter_config.json").exists(),
            model_mode="unloaded",
            ffmpeg_available=ffmpeg_bin is not None,
        )

    return HealthResponse(
        status="ok",
        device=_asr_engine.device,
        base_model=_asr_engine.base_model_id,
        adapter_path=str(_asr_engine.adapter_path or ""),
        adapter_loaded=_asr_engine.adapter_loaded,
        model_mode=_asr_engine.model_mode,
        ffmpeg_available=ffmpeg_bin is not None,
    )


@app.post("/normalize", response_model=NormalizeResponse)
async def normalize_text_endpoint(payload: NormalizeRequest) -> NormalizeResponse:
    """Transliterate Devanagari / mixed text into clean Romanized Hinglish."""
    return NormalizeResponse(
        input_text=payload.text,
        hinglish_text=normalize_hinglish_text(
            payload.text, transliteration_method=payload.method
        ),
    )


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    file: UploadFile = File(..., description="Audio blob (.wav, .mp3, .webm, .ogg, .m4a, .flac)"),
    compare_base: bool = Form(True),
    normalize_output: bool = Form(True),
    chunk_length_s: float = Form(28.0),
) -> TranscribeResponse:
    """Convert uploaded or browser-recorded audio to 16kHz mono PCM and transcribe
    into Romanized Hinglish (with optional side-by-side Base Whisper comparison).
    """
    filename = file.filename or "recording.webm"
    ext = Path(filename).suffix.lower() or ".webm"
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported audio extension '{ext}'. "
                f"Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            ),
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit.",
        )

    if chunk_length_s < 5.0 or chunk_length_s > 30.0:
        raise HTTPException(
            status_code=400,
            detail="chunk_length_s must be between 5.0 and 30.0 seconds.",
        )

    def _run_inference():
        engine = get_engine()
        with _inference_lock:
            return engine.transcribe(
                audio_source=audio_bytes,
                filename=filename,
                compare_base=compare_base,
                normalize_output=normalize_output,
                chunk_length_s=chunk_length_s,
            )

    try:
        result = await run_in_threadpool(_run_inference)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Audio decode or inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return TranscribeResponse(**result.to_dict())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        reload=False,
    )

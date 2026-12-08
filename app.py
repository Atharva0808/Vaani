"""Hugging Face Spaces entrypoint for Vaani FastAPI Backend (ZeroGPU & CPU compatible).

Includes:
- ZeroGPU-safe CPU preloading (`infer_device -> 'cpu'`) + dynamic `.to('cuda')` inside `@spaces.GPU`
- 80 Hz Butterworth high-pass filter + 98th-percentile RMS auto-gain + 180ms onset padding so
  soft/quiet speech is boosted cleanly without clipping opening syllables
- Balanced decoder LoRA scale (`0.40`) + Romanized Hinglish `prompt_ids` decoder conditioning
  (eliminating call-center dataset hallucinations like 'haloo')
- Perso-Arabic (`<|ur|>`, `<|ar|>`, `<|fa|>`) token suppression on the Stock Whisper pass.
"""

from __future__ import annotations

import copy
import inspect
import os
import re
import threading
from pathlib import Path
from typing import Any, List

os.environ["GRADIO_SSR_MODE"] = "false"
os.environ["VAANI_LAZY_LOAD"] = "true"
os.environ.setdefault("VAANI_CORS_ORIGINS", "*")

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:

    class _SpacesFallback:
        @staticmethod
        def GPU(*_args: object, **_kwargs: object):
            def _decorator(fn):
                return fn

            return _decorator

    spaces = _SpacesFallback()  # type: ignore[assignment]

import librosa
import numpy as np
import peft.peft_model
import peft.utils.save_and_load
import torch
import uvicorn
from fastapi import File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from peft.tuners.lora.layer import LoraLayer
from scipy.signal import butter, sosfiltfilt

import backend.main as backend_main
import src.inference as inference_mod
from backend.main import (
    ADAPTER_PATH,
    ALLOWED_EXTENSIONS,
    BASE_MODEL_ID,
    MAX_UPLOAD_BYTES,
    MERGE_ADAPTER,
    TranscribeResponse,
    VaaniASR,
    app,
)

# Force PEFT safetensors loader to map weights into CPU RAM first on ZeroGPU startup
setattr(peft.utils.save_and_load, "infer_device", lambda: "cpu")
if hasattr(peft.peft_model, "infer_device"):
    setattr(peft.peft_model, "infer_device", lambda: "cpu")

HINGLISH_STYLE_PROMPT = (
    "hello bhai, mera naam atharva hai. aaj subah ya kal shaam ko gym chalna hai? "
    "phir direct ghar jaana hai, morning mein deployment push karna hai."
)

ORTHOGRAPHY_FIXES = (
    (r"\bhall?oo+\b", "hello"),
    (r"\b(mera|tera|uska|apna|tumhara|hamara)\s+nam\b", r"\1 naam"),
    (r"\bapka\s+nam\b", "aapka naam"),
)

_orig_load_audio = inference_mod.load_audio_16k_mono


def _clean_orthography(text: str) -> str:
    out = text
    for pat, rep in ORTHOGRAPHY_FIXES:
        out = re.sub(pat, rep, out)
    return out


def _conditioned_load_audio(*args: Any, **kwargs: Any):
    wav, sr = _orig_load_audio(*args, **kwargs)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size > 0:
        wav = wav - float(np.mean(wav))
        if wav.size > int(0.15 * sr):
            try:
                sos = butter(4, 80.0, btype="highpass", fs=float(sr), output="sos")
                wav = sosfiltfilt(sos, wav).astype(np.float32)
            except Exception:
                pass
        if wav.size > int(0.5 * sr):
            try:
                _, idx = librosa.effects.trim(wav, top_db=42)
                pad = int(0.22 * sr)
                s = max(0, int(idx[0]) - pad)
                e = min(wav.size, int(idx[1]) + pad)
                if e - s >= int(0.25 * sr):
                    wav = wav[s:e]
            except Exception:
                pass
        p98 = float(np.percentile(np.abs(wav), 98))
        peak = float(np.max(np.abs(wav)))
        if 0.003 < p98 < 0.48 and peak > 1e-5:
            gain = min(6.0, 0.48 / p98, 0.94 / peak)
            if gain > 1.0:
                wav = (wav * gain).astype(np.float32)
        pad_samples = int(0.18 * sr)
        wav = np.pad(wav, (pad_samples, pad_samples), mode="constant")
        wav = np.clip(wav, -1.0, 1.0)
    return wav, sr


inference_mod.load_audio_16k_mono = _conditioned_load_audio

_init_lock = threading.Lock()


def _apply_engine_patches(engine: VaaniASR) -> VaaniASR:
    """Calibrate encoder/decoder LoRA scales, add Hinglish prompt conditioning, and suppress Urdu."""
    enc_scale = float(os.environ.get("VAANI_ENCODER_LORA_SCALE", "0.0"))
    dec_scale = float(os.environ.get("VAANI_DECODER_LORA_SCALE", "0.40"))
    for name, mod in engine.model.named_modules():
        if isinstance(mod, LoraLayer) and hasattr(mod, "set_scale"):
            try:
                mod.set_scale("default", enc_scale if ".encoder." in name else dec_scale)
            except Exception:
                pass

    unk_id = engine.processor.tokenizer.unk_token_id
    sot_id = engine.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    suppress_script_ids: List[int] = []
    for tok in ("<|ur|>", "<|ar|>", "<|fa|>", "<|ps|>", "<|sd|>"):
        tid = engine.processor.tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid != unk_id and tid >= 0:
            suppress_script_ids.append(tid)

    @torch.inference_mode()
    def _patched_generate_for_chunks(
        model: Any,
        chunks: List[np.ndarray],
        sr: int = 16000,
        num_beams: int = 3,
        max_new_tokens: int = 225,
        force_english_transcribe: bool = True,
    ) -> str:
        outputs: List[str] = []
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_beams": max(num_beams, 3),
            "repetition_penalty": 1.08,
        }
        if force_english_transcribe:
            gen_kwargs["language"] = "english"
            gen_kwargs["task"] = "transcribe"
            try:
                prompt_ids = engine.processor.get_prompt_ids(
                    HINGLISH_STYLE_PROMPT, return_tensors="pt"
                ).to(engine.device)
                gen_kwargs["prompt_ids"] = prompt_ids
            except Exception:
                pass
        else:
            gen_cfg = copy.deepcopy(model.generation_config)
            lang_to_id = getattr(gen_cfg, "lang_to_id", None)
            if isinstance(lang_to_id, dict):
                for tok in ("<|ur|>", "<|ar|>", "<|fa|>", "<|ps|>", "<|sd|>"):
                    lang_to_id.pop(tok, None)
            if suppress_script_ids:
                base_sup = list(getattr(gen_cfg, "suppress_tokens", None) or [])
                gen_cfg.suppress_tokens = sorted(set(base_sup + suppress_script_ids))
            gen_kwargs["generation_config"] = gen_cfg

        for segment in chunks:
            inputs = engine.processor.feature_extractor(
                segment, sampling_rate=sr, return_tensors="pt"
            )
            input_features = inputs.input_features.to(
                device=engine.device, dtype=engine.torch_dtype
            )
            generated_ids = model.generate(input_features=input_features, **gen_kwargs)
            seq = generated_ids[0].tolist()
            if isinstance(sot_id, int) and sot_id in seq:
                seq = seq[seq.index(sot_id) :]
            text = engine.processor.tokenizer.decode(
                seq, skip_special_tokens=True
            ).strip()
            outputs.append(_clean_orthography(text) if force_english_transcribe else text)

        return _clean_orthography(inference_mod._merge_chunk_transcripts(outputs))

    setattr(engine, "_generate_for_chunks", _patched_generate_for_chunks)
    return engine


def get_space_engine() -> VaaniASR:
    if backend_main._asr_engine is None:
        with _init_lock:
            if backend_main._asr_engine is None:
                eng = VaaniASR(
                    base_model_id=BASE_MODEL_ID,
                    adapter_path=ADAPTER_PATH,
                    device="cpu",
                    merge_adapter=MERGE_ADAPTER,
                )
                backend_main._asr_engine = _apply_engine_patches(eng)
    return backend_main._asr_engine


def _has_real_cuda_gpu() -> bool:
    try:
        if not torch.cuda.is_available():
            return False
        torch.empty(1, device="cuda")
        return True
    except Exception:
        return False


get_space_engine()


@spaces.GPU(duration=60)
def run_zerogpu_inference(
    audio_bytes: bytes,
    filename: str,
    compare_base: bool = True,
    normalize_output: bool = True,
    chunk_length_s: float = 28.0,
) -> dict:
    engine = get_space_engine()
    if _has_real_cuda_gpu():
        if engine.device != "cuda":
            engine.model.to("cuda")
            engine.device = "cuda"
    else:
        if engine.device != "cpu":
            engine.model.to("cpu")
            engine.device = "cpu"

    res = engine.transcribe(
        audio_source=audio_bytes,
        filename=filename,
        compare_base=compare_base,
        normalize_output=normalize_output,
        chunk_length_s=chunk_length_s,
        num_beams=3,
    )
    res.hinglish_transcript = _clean_orthography(res.hinglish_transcript)
    return res.to_dict()


@spaces.GPU(duration=60)
def gradio_transcribe_filepath(audio_filepath: str | None) -> tuple[str, str]:
    if not audio_filepath:
        return "", ""
    raw_bytes = Path(audio_filepath).read_bytes()
    out = run_zerogpu_inference(
        audio_bytes=raw_bytes,
        filename=Path(audio_filepath).name,
        compare_base=True,
        normalize_output=True,
    )
    return out.get("base_whisper_transcript") or "", out.get("hinglish_transcript") or ""


app.router.routes = [
    r for r in app.router.routes if getattr(r, "path", None) != "/transcribe"
]


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_space_endpoint(
    file: UploadFile = File(...),
    compare_base: bool = Form(True),
    normalize_output: bool = Form(True),
    chunk_length_s: float = Form(28.0),
) -> TranscribeResponse:
    filename = file.filename or "recording.wav"
    ext = Path(filename).suffix.lower() or ".wav"
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio extension '{ext}'.")

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 25MB limit.")

    def _execute() -> dict:
        try:
            return run_zerogpu_inference(
                audio_bytes=audio_bytes,
                filename=filename,
                compare_base=compare_base,
                normalize_output=normalize_output,
                chunk_length_s=chunk_length_s,
            )
        except Exception:
            engine = get_space_engine()
            if engine.device != "cpu":
                engine.model.to("cpu")
                engine.device = "cpu"
            res = engine.transcribe(
                audio_source=audio_bytes,
                filename=filename,
                compare_base=compare_base,
                normalize_output=normalize_output,
                chunk_length_s=chunk_length_s,
                num_beams=3,
            )
            res.hinglish_transcript = _clean_orthography(res.hinglish_transcript)
            return res.to_dict()

    result_dict = await run_in_threadpool(_execute)
    return TranscribeResponse(**result_dict)


def _attach_gradio_ui() -> None:
    try:
        import gradio as gr  # type: ignore[import-not-found]
    except ImportError:
        return

    with gr.Blocks(title="Vaani ASR API") as demo:
        gr.Markdown(
            "## Vaani — Hinglish Whisper LoRA API\n"
            "FastAPI `/health` and `/transcribe` endpoints are live for the Vercel frontend."
        )
        audio_in = gr.Audio(
            sources=["microphone", "upload"], type="filepath", label="Test Audio"
        )
        btn = gr.Button("Transcribe")
        with gr.Row():
            base_out = gr.Textbox(label="Stock Whisper-small")
            vaani_out = gr.Textbox(label="Vaani (Whisper-small + LoRA)")
        btn.click(gradio_transcribe_filepath, inputs=[audio_in], outputs=[base_out, vaani_out])

    mount_kwargs: dict[str, object] = {}
    if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters:
        mount_kwargs["ssr_mode"] = False

    gr.mount_gradio_app(app, demo, path="/", **mount_kwargs)


_attach_gradio_ui()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)

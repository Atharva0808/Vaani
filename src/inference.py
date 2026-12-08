"""Fast production inference pipeline for Vaani (Hinglish Whisper LoRA ASR).

Features:
- Loads either a PEFT LoRA adapter (`adapter_config.json`) or merged Whisper weights.
- Memory-efficient side-by-side Base vs. Fine-Tuned transcription using PEFT's
  `disable_adapter()` context (zero duplicate VRAM/RAM overhead).
- Handles long audio (>30s) via overlapping sliding-window chunking and boundary deduplication.
- Windows-compatible `.wav`/`.mp3`/`.webm`/`.ogg`/`.m4a`/`.flac` decoding to 16kHz mono PCM
  via `soundfile`, system or bundled `ffmpeg`, and `librosa` fallback.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, PeftModel
from peft.tuners.lora.layer import LoraLayer
from scipy.signal import butter, sosfiltfilt
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.data_prep import normalize_hinglish_text

logger = logging.getLogger("vaani.inference")

TARGET_SAMPLE_RATE = 16000


def find_ffmpeg_executable() -> Optional[str]:
    """Locate `ffmpeg` on PATH or fall back to `imageio-ffmpeg`'s bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_with_ffmpeg(
    audio_bytes: bytes,
    suffix: str = ".webm",
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Decode arbitrary browser/compressed audio bytes (webm/ogg/mp3/m4a) to 16kHz mono float32."""
    ffmpeg_bin = find_ffmpeg_executable()
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg is required to decode compressed/WebM audio. "
            "Install `imageio-ffmpeg` (pip install imageio-ffmpeg) or add ffmpeg to Windows PATH."
        )

    # Use a temporary input file because WebM/MP4 containers often require seeking
    with tempfile.NamedTemporaryFile(suffix=suffix or ".audio", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            tmp_path,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg audio decode failed: {err or 'unknown error'}")
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return wav
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


HINGLISH_STYLE_PROMPT = (
    "hello bhai, mera naam atharva hai. aaj subah ya kal shaam ko gym chalna hai? "
    "phir direct ghar jaana hai, morning mein deployment push karna hai."
)

ORTHOGRAPHY_FIXES = (
    (r"\bhall?oo+\b", "hello"),
    (r"\b(mera|tera|uska|apna|tumhara|hamara)\s+nam\b", r"\1 naam"),
    (r"\bapka\s+nam\b", "aapka naam"),
)


def _clean_hinglish_orthography(text: str) -> str:
    import re

    out = text
    for pat, rep in ORTHOGRAPHY_FIXES:
        out = re.sub(pat, rep, out)
    return out


def _condition_speech_waveform(wav: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """High-pass filter (<80 Hz rumble/clicks), gentle silence trim, RMS auto-gain for soft
    speech, and 200ms onset/offset padding so opening consonants are never clipped.
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav

    wav = wav - float(np.mean(wav))

    # 1. 80 Hz Butterworth high-pass removes laptop fan hum & desk/trackpad thumps
    if wav.size > int(0.15 * sr):
        try:
            sos = butter(4, 80.0, btype="highpass", fs=float(sr), output="sos")
            wav = sosfiltfilt(sos, wav).astype(np.float32)
        except Exception:
            pass

    # 2. Gentle trim (42 dB threshold) so soft breathy starts like 'Hello' are never cut
    if wav.size > int(0.5 * sr):
        try:
            _, idx = librosa.effects.trim(wav, top_db=42)
            pad = int(0.22 * sr)
            start = max(0, int(idx[0]) - pad)
            end = min(wav.size, int(idx[1]) + pad)
            if end - start >= int(0.25 * sr):
                wav = wav[start:end]
        except Exception:
            pass

    # 3. 98th-percentile linear RMS/peak boost (no nonlinear tanh distortion on nasal /m/ vs /n/)
    p98 = float(np.percentile(np.abs(wav), 98))
    peak = float(np.max(np.abs(wav)))
    if 0.003 < p98 < 0.48 and peak > 1e-5:
        gain = min(6.0, 0.48 / p98, 0.94 / peak)
        if gain > 1.0:
            wav = (wav * gain).astype(np.float32)

    # 4. Pad 180ms digital silence at both ends so Whisper never drops the first syllable
    pad_samples = int(0.18 * sr)
    wav = np.pad(wav, (pad_samples, pad_samples), mode="constant")
    return np.clip(wav, -1.0, 1.0)


def load_audio_16k_mono(
    source: Union[str, Path, bytes, np.ndarray],
    filename: Optional[str] = None,
    orig_sr: Optional[int] = None,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> Tuple[np.ndarray, int]:
    """Load an audio file path, raw bytes, or numpy waveform as 16kHz mono float32."""
    if isinstance(source, np.ndarray):
        wav = np.asarray(source, dtype=np.float32)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1)
        if orig_sr and orig_sr != target_sr:
            wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)
        return _condition_speech_waveform(wav, target_sr), target_sr

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        raw_bytes = path.read_bytes()
        suffix = path.suffix.lower()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        suffix = Path(filename).suffix.lower() if filename else ".webm"
    else:
        raise TypeError(f"Unsupported audio source type: {type(source)}")

    if not raw_bytes:
        raise ValueError("Audio payload is empty.")

    # Fast path for WAV / FLAC / OGG via soundfile (no subprocess)
    if suffix in (".wav", ".flac", ".ogg"):
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = np.mean(wav, axis=-1)
            if sr != target_sr:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            return _condition_speech_waveform(wav, target_sr), target_sr
        except Exception:
            pass

    # Compressed/browser formats (.webm, .mp3, .m4a, opus-in-ogg, etc.) via ffmpeg
    try:
        wav = _decode_with_ffmpeg(raw_bytes, suffix=suffix, target_sr=target_sr)
        if wav.size > 0:
            return _condition_speech_waveform(wav, target_sr), target_sr
    except Exception as ffmpeg_err:
        logger.debug("ffmpeg decode failed (%s), trying librosa fallback.", ffmpeg_err)
        # Final fallback via librosa on temp file
        with tempfile.NamedTemporaryFile(suffix=suffix or ".audio", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        try:
            wav, _ = librosa.load(tmp_path, sr=target_sr, mono=True)
            return _condition_speech_waveform(wav.astype(np.float32), target_sr), target_sr
        except Exception as librosa_err:
            raise RuntimeError(
                f"Unable to decode audio '{filename or suffix}'. "
                f"ffmpeg error: {ffmpeg_err}; librosa error: {librosa_err}"
            ) from librosa_err
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    raise ValueError("Decoded audio contains 0 samples.")


def _merge_chunk_transcripts(chunks: List[str], max_overlap_words: int = 8) -> str:
    """Deduplicate overlapping words at chunk boundaries for >30s audio."""
    cleaned = [c.strip() for c in chunks if c and c.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    merged_words = cleaned[0].split()
    for next_chunk in cleaned[1:]:
        next_words = next_chunk.split()
        best_overlap = 0
        limit = min(max_overlap_words, len(merged_words), len(next_words))
        for k in range(limit, 0, -1):
            tail = [w.lower() for w in merged_words[-k:]]
            head = [w.lower() for w in next_words[:k]]
            if tail == head:
                best_overlap = k
                break
        merged_words.extend(next_words[best_overlap:])

    return " ".join(merged_words)


@dataclass
class TranscriptionResult:
    hinglish_transcript: str
    base_whisper_transcript: Optional[str]
    inference_time_ms: float
    base_inference_time_ms: Optional[float]
    audio_duration_s: float
    rtf: float
    adapter_loaded: bool
    device: str
    chunks_processed: int
    model_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VaaniASR:
    """Production ASR inference engine for Vaani (Whisper-small + LoRA Hinglish)."""

    def __init__(
        self,
        base_model_id: str = "openai/whisper-small",
        adapter_path: Optional[Union[str, Path]] = "artifacts/whisper-small-hinglish-lora",
        device: Optional[str] = None,
        merge_adapter: bool = False,
    ) -> None:
        self.base_model_id = base_model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.processor: WhisperProcessor
        self.model: Any
        self._separate_base_model: Optional[WhisperForConditionalGeneration] = None
        self.adapter_loaded = False
        self.model_mode = "base_only"

        self._load_models(merge_adapter=merge_adapter)

    def _load_processor_safe(self, path: Path) -> WhisperProcessor:
        """Load WhisperProcessor from `path`, gracefully handling transformers 5.x -> 4.x
        `extra_special_tokens` list-vs-dict schema differences in `tokenizer_config.json`.
        """
        tok_cfg_path = path / "tokenizer_config.json"
        if tok_cfg_path.exists():
            try:
                tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                if isinstance(tok_cfg.get("extra_special_tokens"), list):
                    tok_cfg.pop("extra_special_tokens", None)
                    tok_cfg_path.write_text(
                        json.dumps(tok_cfg, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
            except Exception as exc:
                logger.debug("Could not sanitize tokenizer_config.json: %s", exc)

        try:
            return WhisperProcessor.from_pretrained(str(path))
        except Exception as exc:
            logger.warning(
                "Falling back to canonical '%s' processor due to local/Colab tokenizer version mismatch: %s",
                self.base_model_id,
                exc,
            )
            return WhisperProcessor.from_pretrained(
                self.base_model_id, language="English", task="transcribe"
            )

    def _load_peft_safe(
        self, base: WhisperForConditionalGeneration, path: Path
    ) -> PeftModel:
        """Load PEFT LoRA adapter, stripping any newer-version null/default keys in
        `adapter_config.json` if local `peft` is older than Colab's `peft`.
        """
        cfg_path = path / "adapter_config.json"
        if cfg_path.exists():
            try:
                raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                valid_keys = set(inspect.signature(LoraConfig.__init__).parameters.keys())
                valid_keys.update({"peft_type", "auto_mapping", "base_model_name_or_path", "revision", "task_type", "inference_mode", "peft_version"})
                unknown_keys = [k for k in raw_cfg.keys() if k not in valid_keys]
                if unknown_keys:
                    for k in unknown_keys:
                        raw_cfg.pop(k, None)
                    cfg_path.write_text(
                        json.dumps(raw_cfg, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
            except Exception as exc:
                logger.debug("Could not sanitize adapter_config.json: %s", exc)

        return PeftModel.from_pretrained(base, str(path), torch_device=self.device)

    def _load_models(self, merge_adapter: bool = False) -> None:
        has_dir = self.adapter_path is not None and self.adapter_path.exists()
        is_peft_adapter = has_dir and (self.adapter_path / "adapter_config.json").exists()
        is_merged_weights = has_dir and not is_peft_adapter and (
            (self.adapter_path / "model.safetensors").exists()
            or (self.adapter_path / "pytorch_model.bin").exists()
        )

        if is_peft_adapter and self.adapter_path is not None:
            logger.info("Loading Whisper-small + PEFT LoRA adapter from %s", self.adapter_path)
            self.processor = self._load_processor_safe(self.adapter_path)
            base = WhisperForConditionalGeneration.from_pretrained(
                self.base_model_id, torch_dtype=self.torch_dtype
            )
            peft_model = self._load_peft_safe(base, self.adapter_path)
            if merge_adapter:
                self.model = peft_model.merge_and_unload()
                self.model_mode = "merged_weights"
            else:
                self.model = peft_model
                self._calibrate_lora_scales()
                self.model_mode = "peft_adapter"
            self.adapter_loaded = True
        elif is_merged_weights and self.adapter_path is not None:
            logger.info("Loading merged fine-tuned Whisper weights from %s", self.adapter_path)
            self.processor = self._load_processor_safe(self.adapter_path)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                str(self.adapter_path), torch_dtype=self.torch_dtype
            )
            self.adapter_loaded = True
            self.model_mode = "merged_weights"
        else:
            logger.warning(
                "No fine-tuned LoRA adapter found at '%s'. Running in base-only preview mode "
                "using '%s'. Train in Colab and extract weights to that folder to enable Vaani LoRA.",
                self.adapter_path,
                self.base_model_id,
            )
            self.processor = WhisperProcessor.from_pretrained(
                self.base_model_id, language="English", task="transcribe"
            )
            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.base_model_id, torch_dtype=self.torch_dtype
            )
            self.adapter_loaded = False
            self.model_mode = "base_only"

        self.model.to(self.device)
        self.model.eval()

    def _calibrate_lora_scales(self) -> None:
        """Keep Whisper's wideband 16kHz encoder pristine (avoiding 8kHz telephony overfitting)
        while gently scaling decoder LoRA adapters so call-center priors don't distort names/English.
        """
        enc_scale = float(os.environ.get("VAANI_ENCODER_LORA_SCALE", "0.0"))
        dec_scale = float(os.environ.get("VAANI_DECODER_LORA_SCALE", "0.40"))
        for name, mod in self.model.named_modules():
            if isinstance(mod, LoraLayer) and hasattr(mod, "set_scale"):
                try:
                    mod.set_scale("default", enc_scale if ".encoder." in name else dec_scale)
                except Exception:
                    pass

    def _persoarabic_suppress_ids(self) -> List[int]:
        """Prevent Stock Whisper from mis-identifying spoken Indian Hindi as Urdu/Arabic script."""
        ids: List[int] = []
        unk_id = self.processor.tokenizer.unk_token_id
        for tok in ("<|ur|>", "<|ar|>", "<|fa|>", "<|ps|>", "<|sd|>"):
            tid = self.processor.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid != unk_id and tid >= 0:
                ids.append(tid)
        return ids

    def _clean_stock_generation_config(self, model: Any) -> Any:
        """Return a generation_config copy with Perso-Arabic language IDs removed from
        `lang_to_id` so `detect_language()` never routes Indian speech into Urdu/Arabic script.
        """
        gen_cfg = copy.deepcopy(model.generation_config)
        lang_to_id = getattr(gen_cfg, "lang_to_id", None)
        if isinstance(lang_to_id, dict):
            for tok in ("<|ur|>", "<|ar|>", "<|fa|>", "<|ps|>", "<|sd|>"):
                lang_to_id.pop(tok, None)
        suppress_ids = self._persoarabic_suppress_ids()
        if suppress_ids:
            base_sup = list(getattr(gen_cfg, "suppress_tokens", None) or [])
            gen_cfg.suppress_tokens = sorted(set(base_sup + suppress_ids))
        return gen_cfg

    def _get_base_model_for_merged(self) -> WhisperForConditionalGeneration:
        """Lazily load Base Whisper-small only when weights are pre-merged and base comparison is requested."""
        if self._separate_base_model is None:
            logger.info("Lazy-loading base '%s' for side-by-side comparison.", self.base_model_id)
            self._separate_base_model = WhisperForConditionalGeneration.from_pretrained(
                self.base_model_id, torch_dtype=self.torch_dtype
            ).to(self.device)
            self._separate_base_model.eval()
        return self._separate_base_model

    def _split_chunks(
        self,
        wav: np.ndarray,
        sr: int = TARGET_SAMPLE_RATE,
        chunk_length_s: float = 28.0,
        stride_s: float = 3.0,
    ) -> List[np.ndarray]:
        max_single_samples = int(30.0 * sr)
        if len(wav) <= max_single_samples:
            return [wav]

        chunk_samples = int(chunk_length_s * sr)
        step_samples = max(int((chunk_length_s - stride_s) * sr), sr)
        chunks: List[np.ndarray] = []
        start = 0
        while start < len(wav):
            end = min(start + chunk_samples, len(wav))
            segment = wav[start:end]
            if len(segment) >= int(0.25 * sr):
                chunks.append(segment)
            if end >= len(wav):
                break
            start += step_samples
        return chunks or [wav]

    @torch.inference_mode()
    def _generate_for_chunks(
        self,
        model: Any,
        chunks: List[np.ndarray],
        sr: int = TARGET_SAMPLE_RATE,
        num_beams: int = 3,
        max_new_tokens: int = 225,
        force_english_transcribe: bool = True,
    ) -> str:
        outputs: List[str] = []
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_beams": num_beams,
            "repetition_penalty": 1.08,
        }
        sot_id = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if force_english_transcribe:
            gen_kwargs["language"] = "english"
            gen_kwargs["task"] = "transcribe"
            try:
                prompt_ids = self.processor.get_prompt_ids(
                    HINGLISH_STYLE_PROMPT, return_tensors="pt"
                ).to(self.device)
                gen_kwargs["prompt_ids"] = prompt_ids
            except Exception:
                pass
        else:
            gen_kwargs["generation_config"] = self._clean_stock_generation_config(model)

        for segment in chunks:
            inputs = self.processor.feature_extractor(
                segment, sampling_rate=sr, return_tensors="pt"
            )
            input_features = inputs.input_features.to(
                device=self.device, dtype=self.torch_dtype
            )
            generated_ids = model.generate(
                input_features=input_features,
                **gen_kwargs,
            )
            seq = generated_ids[0].tolist()
            if isinstance(sot_id, int) and sot_id in seq:
                seq = seq[seq.index(sot_id) :]
            text = self.processor.tokenizer.decode(
                seq, skip_special_tokens=True
            ).strip()
            outputs.append(text)

        return _merge_chunk_transcripts(outputs)

    def transcribe(
        self,
        audio_source: Union[str, Path, bytes, np.ndarray],
        filename: Optional[str] = None,
        orig_sr: Optional[int] = None,
        compare_base: bool = False,
        normalize_output: bool = True,
        chunk_length_s: float = 28.0,
        stride_s: float = 3.0,
        num_beams: int = 3,
    ) -> TranscriptionResult:
        """Transcribe an audio clip into Romanized Hinglish (optionally comparing with Base Whisper)."""
        wav, sr = load_audio_16k_mono(audio_source, filename=filename, orig_sr=orig_sr)
        duration_s = round(float(len(wav) / sr), 3)
        chunks = self._split_chunks(wav, sr=sr, chunk_length_s=chunk_length_s, stride_s=stride_s)

        # 1. Fine-tuned Hinglish LoRA pass (or Base pass if adapter not yet installed)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_hinglish = self._generate_for_chunks(
            self.model,
            chunks,
            sr=sr,
            num_beams=num_beams,
            force_english_transcribe=True,
        )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        ft_ms = (time.perf_counter() - t0) * 1000.0

        hinglish_text = (
            _clean_hinglish_orthography(normalize_hinglish_text(raw_hinglish))
            if normalize_output
            else raw_hinglish
        )

        # 2. Optional Base Whisper-small comparison pass
        base_text: Optional[str] = None
        base_ms: Optional[float] = None
        if compare_base:
            if self.model_mode == "base_only":
                # Base model already ran; raw unnormalized Whisper auto-detect pass shows default behavior
                t_b0 = time.perf_counter()
                base_text = self._generate_for_chunks(
                    self.model,
                    chunks,
                    sr=sr,
                    num_beams=num_beams,
                    force_english_transcribe=False,
                )
                base_ms = (time.perf_counter() - t_b0) * 1000.0
            elif self.model_mode == "peft_adapter":
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t_b0 = time.perf_counter()
                with self.model.disable_adapter():
                    base_text = self._generate_for_chunks(
                        self.model,
                        chunks,
                        sr=sr,
                        num_beams=num_beams,
                        force_english_transcribe=False,
                    )
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                base_ms = (time.perf_counter() - t_b0) * 1000.0
            else:
                base_model = self._get_base_model_for_merged()
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t_b0 = time.perf_counter()
                base_text = self._generate_for_chunks(
                    base_model,
                    chunks,
                    sr=sr,
                    num_beams=num_beams,
                    force_english_transcribe=False,
                )
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                base_ms = (time.perf_counter() - t_b0) * 1000.0

        rtf = round((ft_ms / 1000.0) / max(duration_s, 1e-3), 4)
        return TranscriptionResult(
            hinglish_transcript=hinglish_text,
            base_whisper_transcript=base_text,
            inference_time_ms=round(ft_ms, 2),
            base_inference_time_ms=round(base_ms, 2) if base_ms is not None else None,
            audio_duration_s=duration_s,
            rtf=rtf,
            adapter_loaded=self.adapter_loaded,
            device=self.device,
            chunks_processed=len(chunks),
            model_mode=self.model_mode,
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Vaani Hinglish ASR inference on an audio clip.")
    parser.add_argument("--audio", required=True, help="Path to .wav/.mp3/.webm/.ogg audio clip.")
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--adapter-path", default="artifacts/whisper-small-hinglish-lora")
    parser.add_argument("--compare-base", action="store_true", default=False)
    parser.add_argument("--merge-adapter", action="store_true", default=False)
    parser.add_argument("--no-normalize", action="store_true", default=False)
    args = parser.parse_args()

    engine = VaaniASR(
        base_model_id=args.base_model,
        adapter_path=args.adapter_path,
        merge_adapter=args.merge_adapter,
    )
    result = engine.transcribe(
        args.audio,
        compare_base=args.compare_base,
        normalize_output=not args.no_normalize,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()

"""Data loading, Devanagari-to-Romanized Hinglish transliteration, audio preprocessing,
and SpecAugment configuration for Vaani (Whisper-small LoRA ASR).
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Devanagari -> Natural Romanized Hinglish Transliteration Engine
# ---------------------------------------------------------------------------

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")
PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")

# High-frequency Hindi words mapped directly to natural conversational Hinglish
HINGLISH_WORD_OVERRIDES: Dict[str, str] = {
    "में": "mein",
    "मैं": "main",
    "है": "hai",
    "हैं": "hain",
    "हूँ": "hoon",
    "हूं": "hoon",
    "था": "tha",
    "थी": "thi",
    "थे": "the",
    "नहीं": "nahi",
    "नही": "nahi",
    "क्या": "kya",
    "क्यों": "kyun",
    "क्योंकि": "kyunki",
    "कैसे": "kaise",
    "कैसा": "kaisa",
    "कैसी": "kaisi",
    "कहाँ": "kahan",
    "कहां": "kahan",
    "कब": "kab",
    "कौन": "kaun",
    "भाई": "bhai",
    "आज": "aaj",
    "कल": "kal",
    "परसों": "parso",
    "अभी": "abhi",
    "आप": "aap",
    "आपका": "aapka",
    "आपकी": "aapki",
    "हम": "hum",
    "हमारा": "hamara",
    "हमारी": "hamari",
    "तुम": "tum",
    "तुम्हारा": "tumhara",
    "मेरा": "mera",
    "मेरी": "meri",
    "मेरे": "mere",
    "यह": "yeh",
    "ये": "ye",
    "वह": "woh",
    "वो": "woh",
    "और": "aur",
    "या": "ya",
    "भी": "bhi",
    "तो": "toh",
    "को": "ko",
    "से": "se",
    "के": "ke",
    "की": "ki",
    "का": "ka",
    "पर": "par",
    "पे": "pe",
    "तक": "tak",
    "लिए": "liye",
    "साथ": "saath",
    "बाद": "baad",
    "पहले": "pehle",
    "एक": "ek",
    "दो": "do",
    "तीन": "teen",
    "चार": "chaar",
    "पाँच": "paanch",
    "पांच": "paanch",
    "बहुत": "bahut",
    "अच्छा": "accha",
    "अच्छे": "acche",
    "अच्छी": "acchi",
    "ठीक": "theek",
    "बिल्कुल": "bilkul",
    "कितने": "kitne",
    "कितना": "kitna",
    "कितनी": "kitni",
    "बजे": "baje",
    "करना": "karna",
    "करने": "karne",
    "करो": "karo",
    "कर": "kar",
    "हो": "ho",
    "होगा": "hoga",
    "होगी": "hogi",
    "रहा": "raha",
    "रही": "rahi",
    "रहे": "rahe",
    "गया": "gaya",
    "गई": "gayi",
    "गए": "gaye",
    "दिया": "diya",
    "लिया": "liya",
    "जाना": "jaana",
    "आना": "aana",
    "चलो": "chalo",
    "कुछ": "kuch",
    "सब": "sab",
    "लोग": "log",
    "बात": "baat",
    "काम": "kaam",
    "समय": "samay",
    "दिन": "din",
    "रात": "raat",
    "सुबह": "subah",
    "शाम": "shaam",
    "भारत": "bharat",
    "हिंदी": "hindi",
    "हिन्दी": "hindi",
    "धन्यवाद": "dhanyavaad",
    "नमस्ते": "namaste",
    "कृपया": "kripya",
    "ज़रूर": "zaroor",
    "जरूर": "zaroor",
    "सिर्फ": "sirf",
    "सिर्फ़": "sirf",
    "ज़्यादा": "zyada",
    "ज्यादा": "zyada",
    "थोड़ा": "thoda",
    "थोडा": "thoda",
    "जल्दी": "jaldi",
}

INDEPENDENT_VOWELS: Dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ऍ": "e",
}

MATRAS: Dict[str, str] = {
    "ा": "a",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "oo",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
    "ॅ": "e",
}

CONSONANTS: Dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
}

NUKTA_MAP: Dict[str, str] = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "ड": "d",
    "ढ": "dh",
    "फ": "f",
    "य": "y",
}

PRECOMPOSED_NUKTA: Dict[str, str] = {
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "d",
    "ढ़": "dh",
    "फ़": "f",
    "य़": "y",
}

DEVANAGARI_DIGITS: Dict[str, str] = {
    "०": "0",
    "१": "1",
    "२": "2",
    "३": "3",
    "४": "4",
    "५": "5",
    "६": "6",
    "७": "7",
    "८": "8",
    "९": "9",
}

HALANT = "्"
NUKTA = "़"
ANUSVARA = "ं"
CHANDRABINDU = "ँ"
VISARGA = "ः"
LABIAL_CONSONANTS = {"प", "फ", "ब", "भ", "म"}


def _transliterate_devanagari_word_phonetic(word: str) -> str:
    """Convert a single Devanagari word into natural Hinglish with Hindi schwa deletion."""
    if word in HINGLISH_WORD_OVERRIDES:
        return HINGLISH_WORD_OVERRIDES[word]

    # Parse into structured tokens so we can apply medial & final schwa deletion accurately.
    # Each element: (kind, base_roman, has_explicit_vowel, raw_char)
    tokens: List[Tuple[str, str, bool, str]] = []
    i = 0
    n = len(word)

    while i < n:
        ch = word[i]

        if ch in DEVANAGARI_DIGITS:
            tokens.append(("digit", DEVANAGARI_DIGITS[ch], True, ch))
            i += 1
            continue

        if ch in INDEPENDENT_VOWELS:
            tokens.append(("vowel", INDEPENDENT_VOWELS[ch], True, ch))
            i += 1
            continue

        if ch in PRECOMPOSED_NUKTA or ch in CONSONANTS:
            base = PRECOMPOSED_NUKTA.get(ch, CONSONANTS.get(ch, ""))
            i += 1
            # Handle combining nukta
            if i < n and word[i] == NUKTA:
                base = NUKTA_MAP.get(ch, base)
                i += 1

            # Check following halant or matra
            if i < n and word[i] == HALANT:
                tokens.append(("conjunct", base, False, ch))
                i += 1
            elif i < n and word[i] in MATRAS:
                matra = MATRAS[word[i]]
                tokens.append(("syllable", base + matra, True, ch))
                i += 1
            else:
                # Consonant carrying an inherent schwa 'a' (subject to schwa deletion)
                tokens.append(("schwa_c", base, False, ch))
            continue

        if ch == ANUSVARA:
            next_ch = word[i + 1] if i + 1 < n else ""
            nasal = "m" if next_ch in LABIAL_CONSONANTS else "n"
            tokens.append(("nasal", nasal, False, ch))
            i += 1
            continue

        if ch == CHANDRABINDU:
            tokens.append(("nasal", "n", False, ch))
            i += 1
            continue

        if ch == VISARGA:
            tokens.append(("nasal", "h", False, ch))
            i += 1
            continue

        if ch in ("।", "॥", "ऽ"):
            i += 1
            continue

        # Any unexpected character inside the span
        i += 1

    # Assemble output applying Hindi schwa-deletion heuristics:
    # 1. Word-final inherent schwa is dropped unless preceded by a conjunct (e.g., "mitra")
    #    or it's a single-consonant token.
    # 2. Word-medial inherent schwa in VC(a)CV where the next token has a full vowel
    #    and previous token is NOT a conjunct is dropped (e.g., करना -> karna, लड़का -> ladka).
    out: List[str] = []
    num_tokens = len(tokens)
    for idx, (kind, text, _, _) in enumerate(tokens):
        if kind != "schwa_c":
            out.append(text)
            continue

        is_first = idx == 0
        is_last = idx == num_tokens - 1
        prev_kind = tokens[idx - 1][0] if idx > 0 else None
        next_kind = tokens[idx + 1][0] if idx + 1 < num_tokens else None
        next_has_vowel = tokens[idx + 1][2] if idx + 1 < num_tokens else False

        if is_last:
            if is_first or prev_kind == "conjunct":
                out.append(text + "a")
            else:
                out.append(text)
        elif (
            not is_first
            and prev_kind != "conjunct"
            and next_kind == "syllable"
            and next_has_vowel
            and num_tokens >= 3
        ):
            # Classic Hindi medial schwa syncope: ka-r(a)-na -> karna
            out.append(text)
        else:
            out.append(text + "a")

    return "".join(out)


def _transliterate_devanagari_indic(text: str) -> str:
    """Optional transliteration via indic-transliteration ITRANS cleaned for Hinglish."""
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    raw = transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    # Clean ITRANS casing and nasal markers into lowercase Hinglish
    cleaned = (
        raw.replace(".n", "n")
        .replace(".N", "n")
        .replace("M", "n")
        .replace("~N", "n")
        .replace("~n", "n")
        .replace("R^i", "ri")
        .replace("Sh", "sh")
        .replace("chh", "chh")
        .lower()
    )
    return cleaned


def devanagari_to_hinglish(text: str, method: str = "hinglish") -> str:
    """Convert any Devanagari spans in `text` to natural Romanized Hinglish while
    preserving existing English/Latin words untouched.

    Args:
        text: Input string (Devanagari, English, or code-switched Hinglish).
        method: "hinglish" (phonetic Hinglish with schwa deletion, recommended)
                or "indic_itrans" (uses `indic-transliteration` library).
    """
    if not text:
        return ""

    if not DEVANAGARI_RE.search(text):
        return text

    if method == "indic_itrans":
        try:
            return DEVANAGARI_RE.sub(
                lambda m: _transliterate_devanagari_indic(m.group(0)), text
            )
        except ImportError:
            logger.warning(
                "indic-transliteration not installed; falling back to built-in Hinglish transliterator."
            )

    return DEVANAGARI_RE.sub(
        lambda m: _transliterate_devanagari_word_phonetic(m.group(0)), text
    )


def normalize_hinglish_text(
    text: str,
    transliteration_method: str = "hinglish",
    keep_apostrophes: bool = False,
) -> str:
    """Normalize a transcript into clean lowercase Romanized Hinglish suitable for
    Whisper fine-tuning and WER/CER evaluation.
    """
    if not text or not isinstance(text, str):
        return ""

    # Unicode normalize & replace curly quotes/dashes
    norm = unicodedata.normalize("NFKC", text)
    norm = (
        norm.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", " ")
        .replace("\u201d", " ")
        .replace("-", " ")
        .replace("—", " ")
        .replace("–", " ")
    )

    # Convert Devanagari segments to natural Romanized Hinglish
    norm = devanagari_to_hinglish(norm, method=transliteration_method)

    # Lowercase and strip punctuation
    norm = norm.lower()
    if keep_apostrophes:
        norm = PUNCT_RE.sub(" ", norm)
    else:
        norm = re.sub(r"[^\w\s]", " ", norm, flags=re.UNICODE)

    # Remove underscores & collapse repeated whitespace
    norm = norm.replace("_", " ")
    norm = WHITESPACE_RE.sub(" ", norm).strip()
    return norm


# ---------------------------------------------------------------------------
# 2. SpecAugment & Waveform Augmentation
# ---------------------------------------------------------------------------


def configure_whisper_specaugment(
    model: Any,
    apply_spec_augment: bool = True,
    mask_time_prob: float = 0.05,
    mask_time_length: int = 10,
    mask_feature_prob: float = 0.04,
    mask_feature_length: int = 10,
) -> Any:
    """Enable SpecAugment inside `WhisperForConditionalGeneration.config` to improve
    robustness against noisy Indian microphone & ambient environments.
    """
    model.config.apply_spec_augment = apply_spec_augment
    model.config.mask_time_prob = mask_time_prob
    model.config.mask_time_length = mask_time_length
    model.config.mask_feature_prob = mask_feature_prob
    model.config.mask_feature_length = mask_feature_length
    return model


def augment_waveform(
    audio_array: np.ndarray,
    sample_rate: int = 16000,
    noise_prob: float = 0.35,
    gain_prob: float = 0.4,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Lightweight waveform augmentation (random gain + gentle Gaussian ambient noise)
    to simulate Indian laptop/mobile microphone recordings without heavy CPU overhead.
    """
    rng = rng or np.random.default_rng()
    wav = np.asarray(audio_array, dtype=np.float32)
    if wav.size == 0:
        return wav

    if rng.random() < gain_prob:
        gain_db = float(rng.uniform(-6.0, 6.0))
        wav = wav * (10.0 ** (gain_db / 20.0))

    if rng.random() < noise_prob:
        rms = float(np.sqrt(np.mean(wav**2)) + 1e-8)
        snr_db = float(rng.uniform(15.0, 30.0))
        noise_rms = rms / (10.0 ** (snr_db / 20.0))
        noise = rng.normal(0.0, noise_rms, size=wav.shape).astype(np.float32)
        wav = wav + noise

    return np.clip(wav, -1.0, 1.0)


# ---------------------------------------------------------------------------
# 3. Hugging Face Dataset Loading with Automatic Fallback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSourceSpec:
    """Specification for a Hugging Face speech dataset source."""

    name: str
    dataset_id: str
    config_name: Optional[str]
    train_split: str
    eval_split: str
    text_column: str
    audio_column: str = "audio"
    accent_filter_col: Optional[str] = None
    accent_filter_keywords: Tuple[str, ...] = ()
    requires_auth: bool = False


# Ordered by openness and Hinglish / Indian-accent quality.
# Public open datasets (`google/fleurs`) work out-of-the-box without HF_TOKEN;
# optional Hinglish / Common Voice / Shrutilipi sources load automatically if accessible.
DEFAULT_DATASET_SOURCES: Tuple[DatasetSourceSpec, ...] = (
    DatasetSourceSpec(
        name="hinglish_prime",
        dataset_id="Oriserve/Whisper-Hindi2Hinglish-Prime",
        config_name=None,
        train_split="train",
        eval_split="validation",
        text_column="text",
        requires_auth=False,
    ),
    DatasetSourceSpec(
        name="fleurs_hi_in",
        dataset_id="google/fleurs",
        config_name="hi_in",
        train_split="train",
        eval_split="validation",
        text_column="transcription",
        requires_auth=False,
    ),
    DatasetSourceSpec(
        name="fleurs_en_in",
        dataset_id="google/fleurs",
        config_name="en_in",
        train_split="train",
        eval_split="validation",
        text_column="transcription",
        requires_auth=False,
    ),
    DatasetSourceSpec(
        name="common_voice_hi",
        dataset_id="mozilla-foundation/common_voice_17_0",
        config_name="hi",
        train_split="train",
        eval_split="validation",
        text_column="sentence",
        requires_auth=True,
    ),
    DatasetSourceSpec(
        name="common_voice_en_in",
        dataset_id="mozilla-foundation/common_voice_17_0",
        config_name="en",
        train_split="train",
        eval_split="validation",
        text_column="sentence",
        accent_filter_col="accent",
        accent_filter_keywords=("india", "south asia", "indian"),
        requires_auth=True,
    ),
)

TEXT_COLUMN_CANDIDATES: Tuple[str, ...] = (
    "sentence",
    "transcription",
    "text",
    "transcript",
    "raw_transcription",
    "normalized_text",
)


def _resolve_text_column(column_names: Sequence[str], preferred: str) -> str:
    if preferred in column_names:
        return preferred
    for cand in TEXT_COLUMN_CANDIDATES:
        if cand in column_names:
            return cand
    raise KeyError(
        f"Could not find a text column among {column_names} (preferred: '{preferred}')."
    )


def _try_load_single_split(
    spec: DatasetSourceSpec,
    split: str,
    max_samples: Optional[int],
    hf_token: Optional[str],
    sampling_rate: int = 16000,
) -> Optional[Any]:
    """Load and standardize a single dataset split, returning None on auth/network miss."""
    from datasets import Audio, Dataset, load_dataset

    load_kwargs: Dict[str, Any] = {
        "split": split,
        "trust_remote_code": True,
    }
    if hf_token:
        load_kwargs["token"] = hf_token

    try:
        if spec.config_name:
            ds = load_dataset(spec.dataset_id, spec.config_name, **load_kwargs)
        else:
            ds = load_dataset(spec.dataset_id, **load_kwargs)
    except Exception as exc:
        logger.warning(
            "Skipping source '%s' (%s/%s split=%s): %s",
            spec.name,
            spec.dataset_id,
            spec.config_name or "default",
            split,
            exc,
        )
        return None

    # Optional Indian accent filter (e.g., Common Voice English)
    if spec.accent_filter_col and spec.accent_filter_col in ds.column_names:
        keywords = tuple(k.lower() for k in spec.accent_filter_keywords)

        def _is_indian_accent(example: Dict[str, Any]) -> bool:
            val = str(example.get(spec.accent_filter_col) or "").lower()
            return any(k in val for k in keywords)

        ds = ds.filter(_is_indian_accent)
        if len(ds) == 0:
            logger.warning(
                "Source '%s' had 0 rows after accent filter; skipping.", spec.name
            )
            return None

    # Cap sample count early before decoding full audio to save RAM/disk on Colab T4
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=42).select(range(max_samples))

    text_col = _resolve_text_column(ds.column_names, spec.text_column)
    if spec.audio_column not in ds.column_names:
        logger.warning(
            "Source '%s' missing audio column '%s'; skipping.",
            spec.name,
            spec.audio_column,
        )
        return None

    # Resample to 16kHz mono float
    ds = ds.cast_column(spec.audio_column, Audio(sampling_rate=sampling_rate))

    # Standardize columns to {"audio", "sentence", "source"}
    keep_cols = {spec.audio_column, text_col}
    drop_cols = [c for c in ds.column_names if c not in keep_cols]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)
    if spec.audio_column != "audio":
        ds = ds.rename_column(spec.audio_column, "audio")
    if text_col != "sentence":
        ds = ds.rename_column(text_col, "sentence")

    ds = ds.add_column("source", [spec.name] * len(ds))
    assert isinstance(ds, Dataset)
    return ds


def load_hinglish_datasets(
    sources: Sequence[DatasetSourceSpec] = DEFAULT_DATASET_SOURCES,
    max_train_samples_per_source: int = 1200,
    max_eval_samples_per_source: int = 200,
    sampling_rate: int = 16000,
    min_duration_s: float = 0.5,
    max_duration_s: float = 30.0,
    transliteration_method: str = "hinglish",
    hf_token: Optional[str] = None,
    seed: int = 42,
) -> Any:
    """Load, standardize, transliterate, filter, and concatenate train/eval datasets.

    Strict split discipline: train and eval splits are loaded and cleaned independently
    to prevent any leakage across splits.
    """
    from datasets import DatasetDict, concatenate_datasets

    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    train_parts: List[Any] = []
    eval_parts: List[Any] = []

    for spec in sources:
        if spec.requires_auth and not token:
            logger.info(
                "Skipping gated source '%s' (%s) because HF_TOKEN is not set.",
                spec.name,
                spec.dataset_id,
            )
            continue

        tr = _try_load_single_split(
            spec,
            split=spec.train_split,
            max_samples=max_train_samples_per_source,
            hf_token=token,
            sampling_rate=sampling_rate,
        )
        if tr is None:
            continue

        ev = _try_load_single_split(
            spec,
            split=spec.eval_split,
            max_samples=max_eval_samples_per_source,
            hf_token=token,
            sampling_rate=sampling_rate,
        )
        if ev is None:
            # If the dataset has no dedicated validation split, hold out 10% cleanly
            split_dict = tr.train_test_split(test_size=0.1, seed=seed)
            tr, ev = split_dict["train"], split_dict["test"]
            if max_eval_samples_per_source and len(ev) > max_eval_samples_per_source:
                ev = ev.select(range(max_eval_samples_per_source))

        train_parts.append(tr)
        eval_parts.append(ev)
        logger.info(
            "Loaded '%s': train=%d, eval=%d", spec.name, len(tr), len(ev)
        )

    if not train_parts:
        raise RuntimeError(
            "Failed to load any Hinglish/Indian speech dataset. "
            "Check internet connectivity or set HF_TOKEN for gated datasets."
        )

    def _clean_split(ds: Any) -> Any:
        def _normalize_and_measure(batch: Dict[str, Any]) -> Dict[str, Any]:
            audio = batch["audio"]
            arr = audio["array"]
            sr = int(audio["sampling_rate"])
            duration = float(len(arr) / sr) if sr > 0 else 0.0
            norm_text = normalize_hinglish_text(
                batch.get("sentence", ""),
                transliteration_method=transliteration_method,
            )
            return {
                "sentence": norm_text,
                "duration_s": duration,
            }

        ds = ds.map(_normalize_and_measure, desc="Normalizing Hinglish transcripts")
        ds = ds.filter(
            lambda x: (
                bool(x["sentence"])
                and len(x["sentence"].split()) >= 1
                and min_duration_s <= x["duration_s"] <= max_duration_s
            ),
            desc="Filtering invalid audio/transcripts",
        )
        return ds

    train_ds = concatenate_datasets(train_parts).shuffle(seed=seed)
    eval_ds = concatenate_datasets(eval_parts)

    train_ds = _clean_split(train_ds)
    eval_ds = _clean_split(eval_ds)

    return DatasetDict({"train": train_ds, "validation": eval_ds})


# ---------------------------------------------------------------------------
# 4. Whisper Feature Extraction & Collator
# ---------------------------------------------------------------------------


def build_feature_mapper(
    processor: Any,
    max_label_length: int = 448,
    apply_waveform_aug: bool = False,
    seed: int = 42,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Return a `.map()` callable converting raw 16kHz audio + Hinglish text into
    Whisper `input_features` and `labels`.
    """
    rng = np.random.default_rng(seed)

    def _prepare(batch: Dict[str, Any]) -> Dict[str, Any]:
        audio = batch["audio"]
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio["sampling_rate"])

        if apply_waveform_aug:
            wav = augment_waveform(wav, sample_rate=sr, rng=rng)

        input_features = processor.feature_extractor(
            wav, sampling_rate=sr
        ).input_features[0]

        labels = processor.tokenizer(
            batch["sentence"],
            truncation=True,
            max_length=max_label_length,
        ).input_ids

        return {
            "input_features": input_features,
            "labels": labels,
        }

    return _prepare


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Dynamic padding collator for Whisper Seq2SeqTrainer with LoRA."""

    processor: Any
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, UnionListOrArray]]
    ) -> Dict[str, Any]:
        import torch

        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Mask padding positions with -100 so CrossEntropyLoss ignores them
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Strip BOS token if tokenizer prepended it (Whisper decoder adds it automatically)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


UnionListOrArray = Any


if __name__ == "__main__":
    # Quick smoke test for Devanagari -> Romanized Hinglish transliteration
    samples = [
        "भाई कल morning में deployment push करना है",
        "आज meeting कितने बजे है?",
        "यह production server बहुत slow चल रहा है, logs check करो!",
        "मैं अभी office से घर जा रहा हूँ।",
    ]
    print("Vaani Hinglish Normalizer Smoke Test:")
    for s in samples:
        print(f"  IN : {s}")
        print(f"  OUT: {normalize_hinglish_text(s)}\n")

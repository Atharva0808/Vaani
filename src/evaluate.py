"""Benchmarking suite comparing Base `openai/whisper-small` vs. Fine-Tuned
`whisper-small + LoRA` (Vaani) on WER, CER, bootstrap 95% CI, latency, RTF,
and slice-based error analysis. Exports JSON and Markdown reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jiwer
import numpy as np
from tqdm import tqdm

from src.data_prep import load_hinglish_datasets, normalize_hinglish_text
from src.inference import VaaniASR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("vaani.evaluate")


def compute_corpus_metrics(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    valid = [(r, h) for r, h in zip(references, hypotheses) if r.strip()]
    if not valid:
        return {"wer": 100.0, "cer": 100.0, "samples": 0}
    refs, hyps = zip(*valid)
    return {
        "wer": round(100.0 * float(jiwer.wer(list(refs), list(hyps))), 2),
        "cer": round(100.0 * float(jiwer.cer(list(refs), list(hyps))), 2),
        "samples": len(valid),
    }


def bootstrap_wer_delta_ci(
    references: List[str],
    base_hyps: List[str],
    ft_hyps: List[str],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute 95% bootstrap confidence interval for (Base WER - Fine-Tuned WER) in percentage points."""
    n = len(references)
    if n < 2:
        return {"mean_wer_reduction_pp": 0.0, "ci95_low_pp": 0.0, "ci95_high_pp": 0.0}

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        r_s = [references[j] for j in idx]
        b_s = [base_hyps[j] for j in idx]
        f_s = [ft_hyps[j] for j in idx]
        base_wer = 100.0 * float(jiwer.wer(r_s, b_s))
        ft_wer = 100.0 * float(jiwer.wer(r_s, f_s))
        deltas[i] = base_wer - ft_wer

    return {
        "mean_wer_reduction_pp": round(float(np.mean(deltas)), 2),
        "ci95_low_pp": round(float(np.percentile(deltas, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(deltas, 97.5)), 2),
    }


def _duration_bucket(duration_s: float) -> str:
    if duration_s < 5.0:
        return "short (<5s)"
    if duration_s <= 15.0:
        return "medium (5-15s)"
    return "long (>15s)"


def _latency_stats(latencies_ms: List[float], durations_s: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_rtf": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_audio_s = max(float(np.sum(durations_s)), 1e-6)
    total_infer_s = float(np.sum(arr)) / 1000.0
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_rtf": round(total_infer_s / total_audio_s, 4),
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Format benchmark JSON into a clean, publication-ready Markdown report."""
    base = report["models"]["base_whisper_small"]
    ft = report["models"]["vaani_whisper_small_lora"]
    ci = report["wer_improvement_bootstrap_95ci"]

    wer_delta = round(base["wer"] - ft["wer"], 2)
    cer_delta = round(base["cer"] - ft["cer"], 2)
    rel_wer = round(100.0 * wer_delta / base["wer"], 1) if base["wer"] > 0 else 0.0

    lines: List[str] = [
        "# Vaani ASR Evaluation Benchmark Report",
        "",
        f"- **Evaluated UTC:** `{report['evaluated_at_utc']}`",
        f"- **Device:** `{report['device']}` | **Adapter Loaded:** `{report['adapter_loaded']}` (`{report['adapter_path']}`)",
        f"- **Evaluation Samples:** `{report['num_samples']}` | **Total Audio:** `{report['total_audio_s']}s`",
        "",
        "## Overall Model Comparison",
        "",
        "| Model | WER (%) ↓ | CER (%) ↓ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | RTF ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Base `openai/whisper-small` (raw) | **{base['wer']:.2f}%** | {base['cer']:.2f}% | {base['latency']['mean_ms']:.1f} | {base['latency']['p95_ms']:.1f} | {base['latency']['mean_rtf']:.4f} |",
        f"| Base `openai/whisper-small` (Devanagari→Romanized) | {base['romanized_wer']:.2f}% | {base['romanized_cer']:.2f}% | {base['latency']['mean_ms']:.1f} | {base['latency']['p95_ms']:.1f} | {base['latency']['mean_rtf']:.4f} |",
        f"| **Vaani `whisper-small + LoRA`** | **{ft['wer']:.2f}%** | **{ft['cer']:.2f}%** | **{ft['latency']['mean_ms']:.1f}** | **{ft['latency']['p95_ms']:.1f}** | **{ft['latency']['mean_rtf']:.4f}** |",
        "",
        f"> **Headline Improvement:** WER reduced by **{wer_delta:+.2f} percentage points** ({rel_wer:+.1f}% relative; 95% bootstrap CI: `[{ci['ci95_low_pp']:+.2f}, {ci['ci95_high_pp']:+.2f}]` pp), CER reduced by **{cer_delta:+.2f} pp**.",
        "",
        "## Slice-Based Error Analysis (by Duration)",
        "",
        "| Duration Slice | Samples | Base WER (%) | Vaani LoRA WER (%) | Δ WER (pp) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for slice_name, stats in report["slices"]["by_duration"].items():
        delta = round(stats["base_wer"] - stats["lora_wer"], 2)
        lines.append(
            f"| {slice_name} | {stats['samples']} | {stats['base_wer']:.2f}% | {stats['lora_wer']:.2f}% | {delta:+.2f} |"
        )

    lines.extend([
        "",
        "## Slice-Based Error Analysis (by Dataset Source)",
        "",
        "| Source | Samples | Base WER (%) | Vaani LoRA WER (%) | Δ WER (pp) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for src_name, stats in report["slices"]["by_source"].items():
        delta = round(stats["base_wer"] - stats["lora_wer"], 2)
        lines.append(
            f"| `{src_name}` | {stats['samples']} | {stats['base_wer']:.2f}% | {stats['lora_wer']:.2f}% | {delta:+.2f} |"
        )

    lines.extend([
        "",
        "## Qualitative Transcript Samples",
        "",
        "| # | Reference (Hinglish) | Base `whisper-small` | Vaani `whisper-small + LoRA` | Base WER | LoRA WER |",
        "| :---: | :--- | :--- | :--- | :---: | :---: |",
    ])
    for idx, ex in enumerate(report["qualitative_samples"], start=1):
        ref = ex["reference"].replace("|", "\\|")
        b_txt = ex["base_raw"].replace("|", "\\|")
        f_txt = ex["lora_hinglish"].replace("|", "\\|")
        lines.append(
            f"| {idx} | {ref} | {b_txt} | {f_txt} | {ex['base_wer']:.1f}% | {ex['lora_wer']:.1f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def evaluate_models(args: argparse.Namespace) -> Dict[str, Any]:
    """Run identical held-out evaluation for Base Whisper vs. Vaani LoRA."""
    datasets = load_hinglish_datasets(
        max_train_samples_per_source=50,  # minimal train load; only validation is evaluated
        max_eval_samples_per_source=args.max_eval_samples_per_source,
        hf_token=args.hf_token,
        seed=args.seed,
    )
    eval_ds = datasets["validation"]
    if args.max_samples and len(eval_ds) > args.max_samples:
        eval_ds = eval_ds.shuffle(seed=args.seed).select(range(args.max_samples))

    engine = VaaniASR(
        base_model_id=args.base_model,
        adapter_path=args.adapter_path,
        merge_adapter=False,
    )

    refs: List[str] = []
    base_raw_hyps: List[str] = []
    base_norm_hyps: List[str] = []
    ft_hyps: List[str] = []
    base_latencies: List[float] = []
    ft_latencies: List[float] = []
    durations: List[float] = []
    sources: List[str] = []
    per_sample_records: List[Dict[str, Any]] = []

    for row in tqdm(eval_ds, desc="Benchmarking Base vs. Vaani LoRA"):
        audio = row["audio"]
        ref = normalize_hinglish_text(row["sentence"])
        if not ref:
            continue

        res = engine.transcribe(
            audio_source=np.asarray(audio["array"], dtype=np.float32),
            orig_sr=int(audio["sampling_rate"]),
            compare_base=True,
            normalize_output=True,
        )

        base_raw = (res.base_whisper_transcript or "").strip()
        base_lower = base_raw.lower()
        base_romanized = normalize_hinglish_text(base_raw)
        ft_text = res.hinglish_transcript

        refs.append(ref)
        base_raw_hyps.append(base_lower)
        base_norm_hyps.append(base_romanized)
        ft_hyps.append(ft_text)
        base_latencies.append(res.base_inference_time_ms or 0.0)
        ft_latencies.append(res.inference_time_ms)
        durations.append(res.audio_duration_s)
        sources.append(str(row.get("source", "unknown")))

        per_sample_records.append(
            {
                "source": str(row.get("source", "unknown")),
                "duration_s": res.audio_duration_s,
                "reference": ref,
                "base_raw": base_raw,
                "base_romanized": base_romanized,
                "lora_hinglish": ft_text,
                "base_wer": round(100.0 * float(jiwer.wer(ref, base_lower)), 2),
                "lora_wer": round(100.0 * float(jiwer.wer(ref, ft_text)), 2),
                "base_ms": res.base_inference_time_ms,
                "lora_ms": res.inference_time_ms,
            }
        )

    base_metrics = compute_corpus_metrics(refs, base_raw_hyps)
    base_romanized_metrics = compute_corpus_metrics(refs, base_norm_hyps)
    ft_metrics = compute_corpus_metrics(refs, ft_hyps)
    ci = bootstrap_wer_delta_ci(refs, base_raw_hyps, ft_hyps, seed=args.seed)

    # Slice analysis by duration and source
    by_duration: Dict[str, Dict[str, Any]] = {}
    for bucket in ("short (<5s)", "medium (5-15s)", "long (>15s)"):
        idxs = [i for i, d in enumerate(durations) if _duration_bucket(d) == bucket]
        if not idxs:
            continue
        b_m = compute_corpus_metrics([refs[i] for i in idxs], [base_raw_hyps[i] for i in idxs])
        f_m = compute_corpus_metrics([refs[i] for i in idxs], [ft_hyps[i] for i in idxs])
        by_duration[bucket] = {
            "samples": len(idxs),
            "base_wer": b_m["wer"],
            "lora_wer": f_m["wer"],
        }

    by_source: Dict[str, Dict[str, Any]] = {}
    for src in sorted(set(sources)):
        idxs = [i for i, s in enumerate(sources) if s == src]
        b_m = compute_corpus_metrics([refs[i] for i in idxs], [base_raw_hyps[i] for i in idxs])
        f_m = compute_corpus_metrics([refs[i] for i in idxs], [ft_hyps[i] for i in idxs])
        by_source[src] = {
            "samples": len(idxs),
            "base_wer": b_m["wer"],
            "lora_wer": f_m["wer"],
        }

    # Highlight most informative qualitative comparisons (mix of top improvements + random)
    sorted_by_gain = sorted(
        per_sample_records,
        key=lambda r: r["base_wer"] - r["lora_wer"],
        reverse=True,
    )
    qualitative = sorted_by_gain[: min(15, len(sorted_by_gain))]

    report: Dict[str, Any] = {
        "project": "Vaani",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": engine.device,
        "base_model": args.base_model,
        "adapter_path": str(args.adapter_path),
        "adapter_loaded": engine.adapter_loaded,
        "num_samples": len(refs),
        "total_audio_s": round(float(np.sum(durations)), 2),
        "models": {
            "base_whisper_small": {
                "wer": base_metrics["wer"],
                "cer": base_metrics["cer"],
                "romanized_wer": base_romanized_metrics["wer"],
                "romanized_cer": base_romanized_metrics["cer"],
                "latency": _latency_stats(base_latencies, durations),
            },
            "vaani_whisper_small_lora": {
                "wer": ft_metrics["wer"],
                "cer": ft_metrics["cer"],
                "latency": _latency_stats(ft_latencies, durations),
            },
        },
        "wer_improvement_bootstrap_95ci": ci,
        "slices": {
            "by_duration": by_duration,
            "by_source": by_source,
        },
        "qualitative_samples": qualitative,
    }

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    logger.info("Wrote JSON benchmark report to %s", out_json.resolve())
    logger.info("Wrote Markdown benchmark report to %s", out_md.resolve())
    logger.info(
        "Summary | Base WER=%.2f%% | Vaani LoRA WER=%.2f%% | Base CER=%.2f%% | Vaani LoRA CER=%.2f%%",
        base_metrics["wer"],
        ft_metrics["wer"],
        base_metrics["cer"],
        ft_metrics["cer"],
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Base openai/whisper-small vs. Vaani LoRA on WER, CER, and latency."
    )
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--adapter-path", default="artifacts/whisper-small-hinglish-lora")
    parser.add_argument("--max-samples", type=int, default=150)
    parser.add_argument("--max-eval-samples-per-source", type=int, default=100)
    parser.add_argument("--output-json", default="artifacts/eval_report.json")
    parser.add_argument("--output-md", default="artifacts/eval_report.md")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    evaluate_models(parse_args(sys.argv[1:]))

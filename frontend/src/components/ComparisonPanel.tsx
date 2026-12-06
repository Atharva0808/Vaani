"use client";

import { useState } from "react";
import { Check, Clock, Copy, Cpu, Layers, SplitSquareHorizontal } from "lucide-react";
import { computeWordDiff } from "@/lib/diff";
import type { TranscribeResponse } from "@/types/asr";

interface ComparisonPanelProps {
  result: TranscribeResponse | null;
  isProcessing: boolean;
}

export function ComparisonPanel({ result, isProcessing }: ComparisonPanelProps) {
  const [copiedWhich, setCopiedWhich] = useState<"vaani" | "base" | null>(null);
  const [highlightDiff, setHighlightDiff] = useState(true);

  const handleCopy = async (text: string, which: "vaani" | "base") => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedWhich(which);
      setTimeout(() => setCopiedWhich(null), 1600);
    } catch {
      // clipboard unavailable
    }
  };

  if (isProcessing && !result) {
    return (
      <section className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {[0, 1].map((idx) => (
          <div
            key={idx}
            className="animate-pulse rounded-2xl border border-zinc-800 bg-surface-900/70 p-6"
          >
            <div className="h-4 w-40 rounded bg-zinc-800" />
            <div className="mt-6 space-y-2.5">
              <div className="h-4 w-full rounded bg-zinc-800/80" />
              <div className="h-4 w-4/5 rounded bg-zinc-800/80" />
            </div>
          </div>
        ))}
      </section>
    );
  }

  if (!result) {
    return (
      <section className="rounded-2xl border border-dashed border-zinc-800 bg-surface-900/40 p-10 text-center">
        <SplitSquareHorizontal className="mx-auto h-7 w-7 text-zinc-600" />
        <p className="mt-3 text-sm font-medium text-zinc-300">
          Side-by-Side Base vs. Vaani LoRA Output
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Record a Hinglish voice clip or upload an audio file above to compare Base{" "}
          <code className="font-mono text-zinc-400">openai/whisper-small</code> against fine-tuned Romanized Hinglish transcription.
        </p>
      </section>
    );
  }

  const diffTokens =
    result.base_whisper_transcript && highlightDiff
      ? computeWordDiff(result.base_whisper_transcript, result.hinglish_transcript)
      : null;

  return (
    <section className="space-y-4">
      {/* Telemetry Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800/80 bg-surface-900/70 px-4 py-2.5 text-xs text-zinc-400">
        <div className="flex flex-wrap items-center gap-4 font-mono">
          <span className="flex items-center gap-1.5 text-zinc-200">
            <Clock className="h-3.5 w-3.5 text-amber-400" />
            {result.inference_time_ms.toFixed(0)} ms
          </span>
          <span>Audio: {result.audio_duration_s.toFixed(2)}s</span>
          <span>RTF: {result.rtf.toFixed(3)}x</span>
          <span className="flex items-center gap-1">
            <Layers className="h-3.5 w-3.5 text-zinc-500" />
            {result.chunks_processed} {result.chunks_processed === 1 ? "chunk" : "chunks"}
          </span>
          <span className="flex items-center gap-1 uppercase">
            <Cpu className="h-3.5 w-3.5 text-zinc-500" />
            {result.device}
          </span>
        </div>

        {result.base_whisper_transcript !== null && (
          <label className="flex cursor-pointer items-center gap-2 select-none text-zinc-300">
            <input
              type="checkbox"
              checked={highlightDiff}
              onChange={(e) => setHighlightDiff(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-zinc-700 bg-zinc-900 accent-amber-500"
            />
            <span>Highlight Hinglish diffs</span>
          </label>
        )}
      </div>

      {/* Side-by-Side Comparison Cards */}
      <div
        className={`grid grid-cols-1 gap-4 ${
          result.base_whisper_transcript !== null ? "md:grid-cols-2" : ""
        }`}
      >
        {/* Left Card: Base Whisper */}
        {result.base_whisper_transcript !== null && (
          <div className="flex flex-col justify-between rounded-2xl border border-zinc-800 bg-surface-900/80 p-6">
            <div>
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-zinc-500" />
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    Base openai/whisper-small
                  </h3>
                </div>
                <div className="flex items-center gap-2">
                  {result.base_inference_time_ms !== null && (
                    <span className="rounded-md bg-zinc-800/90 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                      {result.base_inference_time_ms.toFixed(0)} ms
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() =>
                      handleCopy(result.base_whisper_transcript || "", "base")
                    }
                    className="rounded-md p-1.5 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
                    title="Copy Base Whisper output"
                  >
                    {copiedWhich === "base" ? (
                      <Check className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                  </button>
                </div>
              </div>

              <p className="mt-4 min-h-[4.5rem] whitespace-pre-wrap text-base leading-relaxed text-zinc-300">
                {result.base_whisper_transcript || (
                  <span className="italic text-zinc-500">(empty transcript)</span>
                )}
              </p>
            </div>

            <div className="mt-5 flex items-center justify-between border-t border-zinc-800/80 pt-3 text-[11px] text-zinc-500">
              <span>Zero-shot pretrained Whisper-small</span>
              <span className="font-mono">
                {result.base_whisper_transcript.trim()
                  ? `${result.base_whisper_transcript.trim().split(/\s+/).length} words`
                  : "0 words"}
              </span>
            </div>
          </div>
        )}

        {/* Right Card: Vaani Fine-Tuned Hinglish LoRA */}
        <div className="flex flex-col justify-between rounded-2xl border border-amber-500/40 bg-gradient-to-b from-amber-500/[0.06] to-surface-900/90 p-6 shadow-lg shadow-amber-950/10">
          <div>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-amber-400" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                  {result.adapter_loaded
                    ? "Vaani · whisper-small + LoRA"
                    : "Vaani · Normalized Preview (LoRA Pending)"}
                </h3>
              </div>
              <div className="flex items-center gap-2">
                <span className="rounded-md bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                  {result.inference_time_ms.toFixed(0)} ms
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy(result.hinglish_transcript, "vaani")}
                  className="rounded-md p-1.5 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
                  title="Copy Hinglish transcript"
                >
                  {copiedWhich === "vaani" ? (
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>
            </div>

            <div className="mt-4 min-h-[4.5rem] text-lg font-medium leading-relaxed text-zinc-50">
              {!result.hinglish_transcript ? (
                <span className="italic text-zinc-500">(empty transcript)</span>
              ) : diffTokens ? (
                <p className="flex flex-wrap gap-x-1.5 gap-y-1">
                  {diffTokens.map((tok, idx) => (
                    <span
                      key={`${tok.word}-${idx}`}
                      className={
                        tok.kind === "changed"
                          ? "rounded bg-amber-500/20 px-1 text-amber-200 ring-1 ring-amber-500/30"
                          : ""
                      }
                    >
                      {tok.word}
                    </span>
                  ))}
                </p>
              ) : (
                <p className="whitespace-pre-wrap">{result.hinglish_transcript}</p>
              )}
            </div>
          </div>

          <div className="mt-5 flex items-center justify-between border-t border-zinc-800/80 pt-3 text-[11px] text-zinc-400">
            <span>
              Mode:{" "}
              <code className="font-mono text-zinc-300">{result.model_mode}</code>
            </span>
            <span className="font-mono">
              {result.hinglish_transcript.trim()
                ? `${result.hinglish_transcript.trim().split(/\s+/).length} words`
                : "0 words"}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

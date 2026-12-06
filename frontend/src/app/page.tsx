"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  AudioWaveform,
  Clock,
  History,
  RefreshCw,
} from "lucide-react";
import { AudioRecorderCard } from "@/components/AudioRecorderCard";
import { ComparisonPanel } from "@/components/ComparisonPanel";
import { fetchHealth, getApiBaseUrl, transcribeAudio } from "@/lib/api";
import type { HealthResponse, HistoryEntry, TranscribeResponse } from "@/types/asr";

export default function VaaniHomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState(true);

  const [compareBase, setCompareBase] = useState(true);
  const [normalizeOutput, setNormalizeOutput] = useState(true);
  const [isProcessing, setIsProcessing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [currentResult, setCurrentResult] = useState<TranscribeResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const refreshHealth = useCallback(async () => {
    setIsCheckingHealth(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch {
      setHealth(null);
      setHealthError(`Backend unreachable at ${getApiBaseUrl()}`);
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const handleSubmitAudio = async (
    blob: Blob,
    filename: string,
    sourceLabel: string
  ) => {
    setIsProcessing(true);
    setErrorMsg(null);
    try {
      const res = await transcribeAudio({
        audioBlob: blob,
        filename,
        compareBase,
        normalizeOutput,
      });
      setCurrentResult(res);
      setHistory((prev) => [
        {
          id: `${Date.now()}`,
          timestamp: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          }),
          sourceLabel,
          result: res,
        },
        ...prev.slice(0, 7),
      ]);
      // Refresh health in case engine lazy-loaded on first request
      if (!health || health.status !== "ok") {
        refreshHealth();
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Unexpected error while transcribing audio."
      );
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="min-h-screen bg-surface-950">
      {/* Top Studio Header */}
      <header className="sticky top-0 z-20 border-b border-zinc-800/80 bg-surface-950/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-400">
              <AudioWaveform className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-zinc-50">
                  Vaani
                </h1>
                <span className="rounded-md border border-zinc-800 bg-surface-900 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  Whisper-Small + LoRA
                </span>
              </div>
              <p className="text-xs text-zinc-500">
                Hinglish &amp; Indian-Accented Automatic Speech Recognition
              </p>
            </div>
          </div>

          {/* Live Backend Status Pill */}
          <button
            type="button"
            onClick={refreshHealth}
            className="flex items-center gap-2 rounded-full border border-zinc-800 bg-surface-900 px-3 py-1.5 text-xs transition hover:border-zinc-700"
            title="Click to re-check FastAPI backend status"
          >
            {isCheckingHealth ? (
              <RefreshCw className="h-3.5 w-3.5 animate-spin text-zinc-400" />
            ) : health ? (
              <span
                className={`h-2 w-2 rounded-full ${
                  health.adapter_loaded ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
            ) : (
              <span className="h-2 w-2 rounded-full bg-red-500" />
            )}
            <span className="font-mono text-[11px] text-zinc-300">
              {health
                ? health.adapter_loaded
                  ? `LoRA Ready · ${health.device.toUpperCase()}`
                  : `Base Preview · ${health.device.toUpperCase()}`
                : "API Offline"}
            </span>
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-5 py-8">
        {/* Backend Offline Notice */}
        {healthError && (
          <div className="flex items-start gap-3 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            <div>
              <p className="font-medium">{healthError}</p>
              <p className="mt-1 text-red-300/80">
                Start the FastAPI backend from <code className="font-mono">d:\Vaani</code> in PowerShell:{" "}
                <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-red-100">
                  .venv\Scripts\python -m uvicorn backend.main:app --reload --port 8000
                </code>
              </p>
            </div>
          </div>
        )}

        {/* Adapter Not Yet Extracted Notice */}
        {health && !health.adapter_loaded && (
          <div className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
            <Activity className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <p className="font-medium">
                Running in Base Whisper preview mode — LoRA adapter not detected yet.
              </p>
              <p className="mt-1 text-amber-200/80">
                Train on Google Colab T4 using{" "}
                <code className="font-mono">notebooks/train_hinglish_whisper_lora.ipynb</code>{" "}
                and extract the downloaded zip into{" "}
                <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono">
                  artifacts/whisper-small-hinglish-lora/
                </code>{" "}
                then restart the backend.
              </p>
            </div>
          </div>
        )}

        {/* Recorder & Upload Studio */}
        <AudioRecorderCard
          isProcessing={isProcessing}
          compareBase={compareBase}
          normalizeOutput={normalizeOutput}
          onCompareBaseChange={setCompareBase}
          onNormalizeOutputChange={setNormalizeOutput}
          onSubmitAudio={handleSubmitAudio}
        />

        {/* Transcription Error */}
        {errorMsg && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300">
            {errorMsg}
          </div>
        )}

        {/* Side-by-Side Comparison Output */}
        <ComparisonPanel result={currentResult} isProcessing={isProcessing} />

        {/* Session History */}
        {history.length > 1 && (
          <section className="rounded-2xl border border-zinc-800/80 bg-surface-900/60 p-5">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
              <History className="h-3.5 w-3.5" />
              <span>Recent Session Transcriptions</span>
            </div>
            <div className="mt-3 divide-y divide-zinc-800/70">
              {history.map((entry) => (
                <button
                  key={entry.id}
                  type="button"
                  onClick={() => setCurrentResult(entry.result)}
                  className="flex w-full items-center justify-between gap-4 py-3 text-left transition hover:bg-zinc-800/30 px-2 rounded-lg"
                >
                  <div className="min-w-0">
                    <p className="truncate text-sm text-zinc-200">
                      {entry.result.hinglish_transcript || "(empty)"}
                    </p>
                    <p className="mt-0.5 truncate font-mono text-[11px] text-zinc-500">
                      {entry.sourceLabel} · {entry.timestamp}
                    </p>
                  </div>
                  <span className="flex shrink-0 items-center gap-1 font-mono text-xs text-amber-400">
                    <Clock className="h-3 w-3" />
                    {entry.result.inference_time_ms.toFixed(0)} ms
                  </span>
                </button>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeAudio } from "@/lib/api";
import { computeWordDiff } from "@/lib/diff";
import type { TranscribeResponse } from "@/types/asr";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

function LiveOscilloscope({ stream }: { stream: MediaStream | null }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !stream) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    let audioCtx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let bins: Uint8Array<ArrayBuffer> | null = null;

    try {
      audioCtx = new AudioContext();
      const src = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 128;
      analyser.smoothingTimeConstant = 0.78;
      src.connect(analyser);
      bins = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
    } catch {
      analyser = null;
    }

    const stems = 48;
    const render = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (
        canvas.width !== Math.floor(rect.width * dpr) ||
        canvas.height !== Math.floor(rect.height * dpr)
      ) {
        canvas.width = Math.floor(rect.width * dpr);
        canvas.height = Math.floor(rect.height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      if (analyser && bins) analyser.getByteFrequencyData(bins);

      const step = rect.width / stems;
      const mid = rect.height / 2;

      for (let i = 0; i < stems; i++) {
        const idx = bins
          ? Math.min(bins.length - 1, Math.floor((i / stems) * bins.length * 0.72))
          : 0;
        const level = bins ? Math.max(0.1, bins[idx] / 255) : 0.12;
        const h = Math.max(4, level * (rect.height - 4));
        const x = i * step + step / 2;

        ctx.strokeStyle = level > 0.4 ? "#E5482E" : "#FAF8F4";
        ctx.lineWidth = 2.2;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(x, mid - h / 2);
        ctx.lineTo(x, mid + h / 2);
        ctx.stroke();
      }
      raf = requestAnimationFrame(render);
    };

    render();
    return () => {
      cancelAnimationFrame(raf);
      audioCtx?.close().catch(() => {});
    };
  }, [stream]);

  return <canvas ref={canvasRef} className="h-9 w-full" aria-hidden="true" />;
}

export function LiveTranscriber() {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [loraLoaded, setLoraLoaded] = useState<boolean>(false);

  const [liveResult, setLiveResult] = useState<TranscribeResponse | null>(null);
  const [clipMeta, setClipMeta] = useState<{
    url: string;
    label: string;
  } | null>(null);
  const [isPlayingClip, setIsPlayingClip] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const checkBackend = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
      if (!res.ok) throw new Error("not ok");
      const data = await res.json();
      setBackendOnline(true);
      setLoraLoaded(Boolean(data?.adapter_loaded));
    } catch {
      setBackendOnline(false);
      setLoraLoaded(false);
    }
  }, []);

  useEffect(() => {
    checkBackend();
  }, [checkBackend]);

  useEffect(() => {
    return () => {
      if (clipMeta?.url) URL.revokeObjectURL(clipMeta.url);
    };
  }, [clipMeta]);

  const runTranscription = useCallback(
    async (blob: Blob, filename: string) => {
      setIsProcessing(true);
      setStatusNote(null);
      try {
        const res = await transcribeAudio({
          audioBlob: blob,
          filename,
          compareBase: true,
          normalizeOutput: true,
        });
        setLiveResult(res);
        setBackendOnline(true);
        setLoraLoaded(res.adapter_loaded);
      } catch (err) {
        const raw = err instanceof Error ? err.message : "";
        if (
          raw.toLowerCase().includes("failed to fetch") ||
          raw.toLowerCase().includes("networkerror")
        ) {
          setBackendOnline(false);
          setStatusNote("Backend server is not running yet.");
        } else {
          setStatusNote(raw || "Could not transcribe audio.");
        }
      } finally {
        setIsProcessing(false);
      }
    },
    []
  );

  const startRecording = async () => {
    setStatusNote(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatusNote("Microphone access requires localhost or HTTPS.");
      return;
    }

    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
      setStream(mediaStream);

      const mime =
        ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"].find(
          (t) => MediaRecorder.isTypeSupported(t)
        ) || "";
      const rec = mime
        ? new MediaRecorder(mediaStream, {
            mimeType: mime,
            audioBitsPerSecond: 128000,
          })
        : new MediaRecorder(mediaStream, { audioBitsPerSecond: 128000 });

      chunksRef.current = [];
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
      };

      rec.onstop = async () => {
        const finalType = rec.mimeType || "audio/webm";
        const ext = finalType.includes("ogg") ? ".ogg" : ".webm";
        const blob = new Blob(chunksRef.current, { type: finalType });
        const filename = `vaani-${Date.now()}${ext}`;
        const url = URL.createObjectURL(blob);

        setClipMeta({ url, label: "Voice recording" });
        mediaStream.getTracks().forEach((t) => t.stop());
        setStream(null);
        await runTranscription(blob, filename);
      };

      recorderRef.current = rec;
      rec.start(200);
      setIsRecording(true);
      setElapsedSec(0);
      timerRef.current = setInterval(() => setElapsedSec((s) => s + 1), 1000);
    } catch {
      setStatusNote("Microphone permission was declined.");
    }
  };

  const stopRecording = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    setIsRecording(false);
  };

  const handleFile = async (file: File | undefined | null) => {
    if (!file) return;
    setStatusNote(null);
    const url = URL.createObjectURL(file);
    setClipMeta({ url, label: file.name });
    await runTranscription(file, file.name);
  };

  const togglePlayback = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  };

  const clearAll = () => {
    setLiveResult(null);
    setClipMeta(null);
    setStatusNote(null);
  };

  const formatTime = (s: number) =>
    `${Math.floor(s / 60)
      .toString()
      .padStart(2, "0")}:${(s % 60).toString().padStart(2, "0")}`;

  const baseTranscript = liveResult?.base_whisper_transcript ?? "";
  const vaaniTranscript = liveResult?.hinglish_transcript ?? "";
  const diffTokens = liveResult
    ? computeWordDiff(baseTranscript, vaaniTranscript)
    : [];

  const copyTranscript = async () => {
    if (!vaaniTranscript) return;
    try {
      await navigator.clipboard.writeText(vaaniTranscript);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore
    }
  };

  return (
    <div
      id="studio"
      onDragOver={(e) => {
        e.preventDefault();
        if (!isRecording && !isProcessing) setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        if (isRecording || isProcessing) return;
        handleFile(e.dataTransfer.files?.[0]);
      }}
      className={`rounded-[26px] border bg-paper-warm p-2.5 transition-colors duration-150 sm:p-3.5 ${
        isDragging ? "border-ink" : "border-rule"
      }`}
    >
      {/* Top Machined Field Recorder Unit */}
      <div className="rounded-[20px] bg-deck px-5 py-4 text-[#FAF8F4] shadow-deck sm:px-6 sm:py-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Left: Record + Upload */}
          <div className="flex flex-wrap items-center gap-2.5">
            {!isRecording ? (
              <button
                type="button"
                onClick={startRecording}
                disabled={isProcessing}
                className="inline-flex h-10 items-center gap-2.5 rounded-full bg-vermilion px-4 text-[14px] font-medium text-white transition-all duration-150 hover:bg-vermilion-hover active:scale-[0.97] disabled:opacity-60"
              >
                <span
                  className={`h-2 w-2 rounded-full bg-white ${
                    isProcessing ? "animate-ping" : ""
                  }`}
                />
                <span>
                  {isProcessing ? "Transcribing…" : "Record Hinglish"}
                </span>
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecording}
                className="inline-flex h-10 items-center gap-2.5 rounded-full bg-white px-4 text-[14px] font-semibold text-ink transition-transform duration-150 active:scale-[0.97]"
              >
                <span className="h-2.5 w-2.5 rounded-[2px] bg-vermilion" />
                <span>Stop</span>
                <span className="font-mono text-[13px] tabular-nums text-vermilion">
                  {formatTime(elapsedSec)}
                </span>
              </button>
            )}

            <button
              type="button"
              disabled={isRecording || isProcessing}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex h-10 items-center gap-2 rounded-full border border-deck-line bg-deck-raised px-4 text-[14px] text-[#D4CFC7] transition-colors hover:border-[#46433E] hover:text-white disabled:opacity-40"
            >
              <svg width="13" height="13" viewBox="0 0 14 14" fill="none">
                <path
                  d="M7 9.5V2.5M7 2.5L4 5.5M7 2.5L10 5.5M2.5 11.5H11.5"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Upload audio</span>
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,.webm,.ogg,.m4a,.flac,audio/*"
              className="hidden"
              onChange={(e) => {
                handleFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </div>

          {/* Right: Playback pill (if clip captured) + Quiet Engine LED */}
          <div className="flex items-center gap-3">
            {clipMeta && (
              <div className="flex items-center gap-2">
                <audio
                  ref={audioRef}
                  src={clipMeta.url}
                  onPlay={() => setIsPlayingClip(true)}
                  onPause={() => setIsPlayingClip(false)}
                  onEnded={() => setIsPlayingClip(false)}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={togglePlayback}
                  className="inline-flex h-8 items-center gap-2 rounded-full border border-deck-line bg-deck-raised px-3 text-[12.5px] text-[#E6E1D8] hover:border-[#46433E]"
                >
                  {isPlayingClip ? (
                    <svg width="9" height="9" viewBox="0 0 10 10" fill="currentColor">
                      <rect x="1.5" y="1.5" width="2.5" height="7" rx="0.6" />
                      <rect x="6" y="1.5" width="2.5" height="7" rx="0.6" />
                    </svg>
                  ) : (
                    <svg width="9" height="9" viewBox="0 0 10 10" fill="currentColor">
                      <path d="M2 1.4v7.2l6.5-3.6L2 1.4z" />
                    </svg>
                  )}
                  <span className="max-w-[140px] truncate font-mono text-[12px]">
                    {clipMeta.label}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={clearAll}
                  className="text-[12.5px] text-[#8A857D] hover:text-white"
                >
                  Clear
                </button>
              </div>
            )}

            {backendOnline !== null && (
              <span className="inline-flex items-center gap-1.5 text-[12px] text-[#8A857D]">
                <span
                  className={`h-2 w-2 rounded-full ${
                    backendOnline
                      ? loraLoaded
                        ? "bg-emerald-400"
                        : "bg-amber-400"
                      : "bg-[#57534E]"
                  }`}
                />
                <span>
                  {backendOnline
                    ? loraLoaded
                      ? "LoRA active"
                      : "Base model ready"
                    : "Engine offline"}
                </span>
              </span>
            )}
          </div>
        </div>

        {/* Live Oscilloscope Strip */}
        <div className="mt-4 flex min-h-[48px] items-center justify-between gap-3 rounded-xl border border-deck-line bg-[#100F0E] px-4 py-2.5">
          {isRecording ? (
            <LiveOscilloscope stream={stream} />
          ) : (
            <>
              <p className="text-[13.5px] text-[#A8A29A]">
                {isProcessing
                  ? "Running Whisper inference on your audio…"
                  : statusNote
                  ? statusNote
                  : liveResult
                  ? `Transcribed ${liveResult.audio_duration_s.toFixed(1)}s audio`
                  : "Hit Record and speak in Hindi + English, or drop a .wav / .mp3 / .webm file."}
              </p>
              <span className="shrink-0 font-mono text-[12px] tabular-nums text-[#6E6A63]">
                16 kHz mono
              </span>
            </>
          )}
        </div>
      </div>

      {/* Bottom Twin Paper Transcript Sheets (100% Real Output Only) */}
      <div className="mt-2.5 grid grid-cols-1 gap-2.5 md:grid-cols-2">
        {/* Left Paper Card: Stock Whisper */}
        <div className="flex min-h-[148px] flex-col justify-between rounded-[18px] bg-paper-card p-5 shadow-card sm:p-6">
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-medium text-ink-muted">
                Stock Whisper-small
              </span>
              {liveResult?.base_inference_time_ms != null && (
                <span className="font-mono text-[12px] tabular-nums text-ink-muted">
                  {Math.round(liveResult.base_inference_time_ms)} ms
                </span>
              )}
            </div>

            {isProcessing ? (
              <div className="mt-4 space-y-2.5 animate-pulse">
                <div className="h-4 w-4/5 rounded bg-paper-warm" />
                <div className="h-4 w-3/5 rounded bg-paper-warm" />
              </div>
            ) : liveResult ? (
              <p className="mt-3.5 text-[16.5px] leading-[1.6] text-ink-secondary">
                {baseTranscript || "—"}
              </p>
            ) : (
              <p className="mt-4 text-[14.5px] leading-[1.6] text-ink-muted">
                Stock model transcript will appear here when you record or upload audio.
              </p>
            )}
          </div>
        </div>

        {/* Right Paper Card: Vaani Hinglish LoRA */}
        <div className="flex min-h-[148px] flex-col justify-between rounded-[18px] bg-paper-card p-5 shadow-card ring-1 ring-ink/10 sm:p-6">
          <div>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-vermilion" />
                <span className="text-[13px] font-semibold text-ink">
                  Vaani · Hinglish LoRA
                </span>
              </div>

              {liveResult && (
                <div className="flex items-center gap-3">
                  <span className="font-mono text-[12px] tabular-nums text-ink-muted">
                    {Math.round(liveResult.inference_time_ms)} ms
                  </span>
                  <button
                    type="button"
                    onClick={copyTranscript}
                    className="rounded-full border border-rule px-2.5 py-0.5 text-[12px] font-medium text-ink-secondary transition-colors hover:border-ink/30 hover:text-ink"
                  >
                    {copied ? "Copied" : "Copy"}
                  </button>
                </div>
              )}
            </div>

            {isProcessing ? (
              <div className="mt-4 space-y-2.5 animate-pulse">
                <div className="h-4 w-5/6 rounded bg-paper-warm" />
                <div className="h-4 w-2/3 rounded bg-paper-warm" />
              </div>
            ) : liveResult ? (
              <p className="mt-3.5 text-[18px] font-semibold leading-[1.58] tracking-[-0.015em] text-ink">
                {diffTokens.length > 0
                  ? diffTokens.map((tok, idx) => (
                      <span key={`${tok.word}-${idx}`}>
                        <span
                          className={
                            tok.kind === "changed"
                              ? "rounded-[4px] bg-marker px-1 py-0.5"
                              : ""
                          }
                        >
                          {tok.word}
                        </span>
                        {idx < diffTokens.length - 1 ? " " : ""}
                      </span>
                    ))
                  : vaaniTranscript || "—"}
              </p>
            ) : (
              <p className="mt-4 text-[14.5px] leading-[1.6] text-ink-muted">
                Your Romanized Hinglish transcript will appear here.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

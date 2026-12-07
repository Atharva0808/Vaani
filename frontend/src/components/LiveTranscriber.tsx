"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeAudio } from "@/lib/api";
import { computeWordDiff } from "@/lib/diff";
import type { TranscribeResponse } from "@/types/asr";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

/**
 * Downsample Float32 mono audio buffer to 16 kHz and encode as lossless 16-bit PCM WAV.
 * Eliminates WebM/Opus consonant muffling and 200ms codec startup clipping.
 */
function encodeWav16kMono(chunks: Float32Array[], inputSampleRate: number): Blob {
  const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  const targetRate = 16000;
  let samples = merged;
  if (inputSampleRate !== targetRate && merged.length > 0) {
    const ratio = inputSampleRate / targetRate;
    const outLength = Math.max(1, Math.round(merged.length / ratio));
    samples = new Float32Array(outLength);
    for (let i = 0; i < outLength; i++) {
      const srcIdx = i * ratio;
      const idx0 = Math.floor(srcIdx);
      const idx1 = Math.min(merged.length - 1, idx0 + 1);
      const frac = srcIdx - idx0;
      samples[i] = merged[idx0] * (1 - frac) + merged[idx1] * frac;
    }
  }

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (pos: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(pos + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true); // Byte rate
  view.setUint16(32, 2, true); // Block align
  view.setUint16(34, 16, true); // 16-bit
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let byteOffset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(
      byteOffset,
      clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff,
      true
    );
    byteOffset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function LiveOscilloscope({ analyser }: { analyser: AnalyserNode | null }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !analyser) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    const bins = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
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

      analyser.getByteFrequencyData(bins);

      const step = rect.width / stems;
      const mid = rect.height / 2;

      for (let i = 0; i < stems; i++) {
        const idx = Math.min(
          bins.length - 1,
          Math.floor((i / stems) * bins.length * 0.72)
        );
        // Boost visual sensitivity so soft speaking still registers lively feedback
        const level = Math.min(1, Math.max(0.1, (bins[idx] / 255) * 1.45));
        const h = Math.max(4, level * (rect.height - 4));
        const x = i * step + step / 2;

        ctx.strokeStyle = level > 0.32 ? "#E5482E" : "#FAF8F4";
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
    return () => cancelAnimationFrame(raf);
  }, [analyser]);

  return <canvas ref={canvasRef} className="h-9 w-full" aria-hidden="true" />;
}

export function LiveTranscriber() {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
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

  const audioCtxRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const pcmChunksRef = useRef<Float32Array[]>([]);
  const sampleRateRef = useRef<number>(16000);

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
          setStatusNote("Backend server is currently offline.");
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
      // Enable OS autoGainControl + noiseSuppression so soft laptop-mic speech
      // is boosted cleanly while background laptop fan hum is suppressed.
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          autoGainControl: true,
          noiseSuppression: true,
          echoCancellation: true,
        },
      });
      streamRef.current = mediaStream;

      const audioCtx = new AudioContext();
      audioCtxRef.current = audioCtx;
      sampleRateRef.current = audioCtx.sampleRate;

      const source = audioCtx.createMediaStreamSource(mediaStream);
      const analyserNode = audioCtx.createAnalyser();
      analyserNode.fftSize = 128;
      analyserNode.smoothingTimeConstant = 0.78;

      const scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
      pcmChunksRef.current = [];
      scriptNode.onaudioprocess = (ev) => {
        const channelData = ev.inputBuffer.getChannelData(0);
        pcmChunksRef.current.push(new Float32Array(channelData));
      };

      source.connect(analyserNode);
      analyserNode.connect(scriptNode);
      scriptNode.connect(audioCtx.destination);

      processorRef.current = scriptNode;
      setAnalyser(analyserNode);
      setIsRecording(true);
      setElapsedSec(0);
      timerRef.current = setInterval(() => setElapsedSec((s) => s + 1), 1000);
    } catch {
      setStatusNote("Microphone permission was declined.");
    }
  };

  const stopRecording = async () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setIsRecording(false);
    setAnalyser(null);

    processorRef.current?.disconnect();
    processorRef.current = null;

    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;

    if (audioCtxRef.current) {
      await audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }

    if (pcmChunksRef.current.length === 0) return;

    const wavBlob = encodeWav16kMono(pcmChunksRef.current, sampleRateRef.current);
    pcmChunksRef.current = [];
    const filename = `vaani-${Date.now()}.wav`;
    const url = URL.createObjectURL(wavBlob);

    setClipMeta({ url, label: "Voice recording" });
    await runTranscription(wavBlob, filename);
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

  const handleReset = () => {
    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }
    setIsPlayingClip(false);
    setLiveResult(null);
    setClipMeta(null);
    setStatusNote(null);
    setCopied(false);
    setElapsedSec(0);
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

  const canReset =
    !isRecording &&
    !isProcessing &&
    Boolean(liveResult || clipMeta || statusNote);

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
          {/* Left: Record + Upload + Reset */}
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

            <button
              type="button"
              disabled={!canReset}
              onClick={handleReset}
              className="inline-flex h-10 items-center gap-2 rounded-full border border-deck-line bg-deck-raised px-4 text-[14px] text-[#D4CFC7] transition-colors hover:border-[#46433E] hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
            >
              <svg width="13" height="13" viewBox="0 0 14 14" fill="none">
                <path
                  d="M2.5 7A4.5 4.5 0 1 1 3.8 10.2M2.5 10.5V7.5H5.5"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Reset</span>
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

          {/* Right: Playback pill + Engine LED */}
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
            <LiveOscilloscope analyser={analyser} />
          ) : (
            <>
              <p className="text-[13.5px] text-[#A8A29A]">
                {isProcessing
                  ? "Running Whisper inference on your audio…"
                  : statusNote
                  ? statusNote
                  : liveResult
                  ? `Transcribed ${liveResult.audio_duration_s.toFixed(1)}s audio`
                  : "Hit Record and speak normally in Hindi + English, or drop an audio file."}
              </p>
              <span className="shrink-0 font-mono text-[12px] tabular-nums text-[#6E6A63]">
                16 kHz WAV
              </span>
            </>
          )}
        </div>
      </div>

      {/* Bottom Twin Paper Transcript Sheets */}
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

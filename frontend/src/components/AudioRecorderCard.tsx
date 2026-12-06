"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  FileAudio,
  Loader2,
  Mic,
  Sparkles,
  Square,
  Upload,
  X,
} from "lucide-react";
import { WaveformVisualizer } from "./WaveformVisualizer";

const SAMPLE_PROMPTS = [
  "Bhai kal morning mein deployment push karna hai",
  "Aaj ki standup meeting kitne baje schedule hui hai?",
  "Production server pe latency spike aa raha hai, logs check karo",
  "Yeh API response kaafi slow lag raha hai, caching add kar dein kya?",
];

interface AudioRecorderCardProps {
  isProcessing: boolean;
  compareBase: boolean;
  normalizeOutput: boolean;
  onCompareBaseChange: (val: boolean) => void;
  onNormalizeOutputChange: (val: boolean) => void;
  onSubmitAudio: (blob: Blob, filename: string, sourceLabel: string) => Promise<void>;
}

export function AudioRecorderCard({
  isProcessing,
  compareBase,
  normalizeOutput,
  onCompareBaseChange,
  onNormalizeOutputChange,
  onSubmitAudio,
}: AudioRecorderCardProps) {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [micError, setMicError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectedClip, setSelectedClip] = useState<{
    blob: Blob;
    filename: string;
    url: string;
    sourceLabel: string;
  } | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Revoke object URL on cleanup
  useEffect(() => {
    return () => {
      if (selectedClip?.url) URL.revokeObjectURL(selectedClip.url);
    };
  }, [selectedClip]);

  const stopTracks = useCallback((mediaStream: MediaStream | null) => {
    mediaStream?.getTracks().forEach((t) => t.stop());
  }, []);

  const startRecording = async () => {
    setMicError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicError("Browser microphone access is unavailable. Try Chrome/Edge over localhost.");
      return;
    }

    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      setStream(mediaStream);

      const preferredTypes = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/ogg;codecs=opus",
      ];
      const mimeType = preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || "";
      const recorder = mimeType
        ? new MediaRecorder(mediaStream, { mimeType })
        : new MediaRecorder(mediaStream);

      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = async () => {
        const finalType = recorder.mimeType || "audio/webm";
        const ext = finalType.includes("ogg") ? ".ogg" : ".webm";
        const blob = new Blob(chunksRef.current, { type: finalType });
        const filename = `vaani-mic-${Date.now()}${ext}`;
        const url = URL.createObjectURL(blob);

        setSelectedClip({
          blob,
          filename,
          url,
          sourceLabel: "Microphone Recording",
        });

        stopTracks(mediaStream);
        setStream(null);
        await onSubmitAudio(blob, filename, "Microphone Recording");
      };

      mediaRecorderRef.current = recorder;
      recorder.start(200);
      setIsRecording(true);
      setElapsedSec(0);
      timerRef.current = setInterval(() => {
        setElapsedSec((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Microphone permission was denied.";
      setMicError(`Could not access microphone: ${msg}`);
    }
  };

  const stopRecording = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setIsRecording(false);
  };

  const handleFileSelected = async (file: File | null | undefined) => {
    if (!file) return;
    setMicError(null);
    const url = URL.createObjectURL(file);
    setSelectedClip({
      blob: file,
      filename: file.name,
      url,
      sourceLabel: file.name,
    });
    await onSubmitAudio(file, file.name, file.name);
  };

  const formatTimer = (sec: number) => {
    const mins = Math.floor(sec / 60)
      .toString()
      .padStart(2, "0");
    const rem = (sec % 60).toString().padStart(2, "0");
    return `${mins}:${rem}`;
  };

  return (
    <section className="rounded-2xl border border-zinc-800/90 bg-surface-900/90 p-6 shadow-2xl shadow-black/40">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-5">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-zinc-100">
            Audio Capture Studio
          </h2>
          <p className="mt-0.5 text-sm text-zinc-400">
            Speak naturally in Hinglish or drop a clip (.wav, .mp3, .webm, .ogg, .m4a). Clips &gt;30s are chunked automatically.
          </p>
        </div>

        {/* Inference Options */}
        <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-300">
          <label className="flex cursor-pointer items-center gap-2 select-none">
            <input
              type="checkbox"
              checked={compareBase}
              onChange={(e) => onCompareBaseChange(e.target.checked)}
              disabled={isProcessing || isRecording}
              className="h-3.5 w-3.5 rounded border-zinc-700 bg-zinc-900 accent-amber-500"
            />
            <span>Compare Base Whisper</span>
          </label>
          <label className="flex cursor-pointer items-center gap-2 select-none">
            <input
              type="checkbox"
              checked={normalizeOutput}
              onChange={(e) => onNormalizeOutputChange(e.target.checked)}
              disabled={isProcessing || isRecording}
              className="h-3.5 w-3.5 rounded border-zinc-700 bg-zinc-900 accent-amber-500"
            />
            <span>Hinglish Normalization</span>
          </label>
        </div>
      </div>

      {/* Live Waveform */}
      <WaveformVisualizer
        stream={stream}
        isRecording={isRecording}
        isProcessing={isProcessing}
      />

      {/* Primary Controls: Record + Dropzone */}
      <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
        {/* Live Microphone Recorder */}
        <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-surface-950/70 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-zinc-400">
              Live Microphone
            </span>
            {isRecording && (
              <span className="font-mono text-xs font-semibold text-amber-400">
                {formatTimer(elapsedSec)}
              </span>
            )}
          </div>

          <div className="mt-4 flex items-center gap-3">
            {!isRecording ? (
              <button
                type="button"
                onClick={startRecording}
                disabled={isProcessing}
                className="inline-flex flex-1 items-center justify-center gap-2.5 rounded-xl bg-amber-500 px-4 py-3 text-sm font-semibold text-zinc-950 transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isProcessing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Processing Audio...
                  </>
                ) : (
                  <>
                    <Mic className="h-4 w-4" />
                    Record Hinglish Audio
                  </>
                )}
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecording}
                className="inline-flex flex-1 items-center justify-center gap-2.5 rounded-xl bg-red-500/90 px-4 py-3 text-sm font-semibold text-white transition hover:bg-red-500"
              >
                <Square className="h-4 w-4 fill-current" />
                Stop &amp; Transcribe ({formatTimer(elapsedSec)})
              </button>
            )}
          </div>
        </div>

        {/* Drag-and-Drop File Upload */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!isProcessing && !isRecording) setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (isProcessing || isRecording) return;
            const file = e.dataTransfer.files?.[0];
            handleFileSelected(file);
          }}
          onClick={() => {
            if (!isProcessing && !isRecording) fileInputRef.current?.click();
          }}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              if (!isProcessing && !isRecording) fileInputRef.current?.click();
            }
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed p-4 text-center transition ${
            isDragging
              ? "border-amber-400 bg-amber-500/10"
              : "border-zinc-700/80 bg-surface-950/50 hover:border-zinc-500 hover:bg-surface-950/90"
          } ${isProcessing || isRecording ? "pointer-events-none opacity-50" : ""}`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,.mp3,.webm,.ogg,.m4a,.flac,audio/*"
            className="hidden"
            onChange={(e) => {
              handleFileSelected(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <Upload className="h-5 w-5 text-zinc-400" />
          <p className="mt-2 text-sm font-medium text-zinc-200">
            Drop an audio clip or <span className="text-amber-400">browse</span>
          </p>
          <p className="mt-0.5 text-xs text-zinc-500">
            WAV, MP3, WebM, OGG, M4A, FLAC · up to 25 MB
          </p>
        </div>
      </div>

      {/* Selected Audio Preview + Re-run */}
      {selectedClip && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800/80 bg-surface-950/60 px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <FileAudio className="h-4 w-4 shrink-0 text-amber-400" />
            <span className="truncate font-mono text-xs text-zinc-300">
              {selectedClip.sourceLabel}
            </span>
          </div>
          <div className="flex items-center gap-3">
            <audio
              controls
              src={selectedClip.url}
              className="h-8 max-w-[240px] opacity-90"
            />
            <button
              type="button"
              disabled={isProcessing || isRecording}
              onClick={() =>
                onSubmitAudio(
                  selectedClip.blob,
                  selectedClip.filename,
                  selectedClip.sourceLabel
                )
              }
              className="rounded-lg border border-zinc-700 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-amber-500/60 hover:text-amber-300 disabled:opacity-40"
            >
              Re-run
            </button>
            <button
              type="button"
              aria-label="Clear audio preview"
              onClick={() => setSelectedClip(null)}
              className="rounded-lg p-1 text-zinc-500 transition hover:bg-zinc-800 hover:text-zinc-300"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {micError && (
        <div className="mt-4 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-300">
          {micError}
        </div>
      )}

      {/* Hinglish Try-Saying Prompts */}
      <div className="mt-5 border-t border-zinc-800/80 pt-4">
        <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-400">
          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
          <span>Try reading aloud while recording:</span>
        </div>
        <div className="mt-2.5 flex flex-wrap gap-2">
          {SAMPLE_PROMPTS.map((phrase) => (
            <span
              key={phrase}
              className="rounded-lg border border-zinc-800 bg-surface-950/70 px-3 py-1.5 text-xs text-zinc-300"
            >
              &ldquo;{phrase}&rdquo;
            </span>
          ))}
        </div>
      </div>
    </section>
  );
}

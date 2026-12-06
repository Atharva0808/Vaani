"use client";

import { useEffect, useRef } from "react";

interface WaveformVisualizerProps {
  stream: MediaStream | null;
  isRecording: boolean;
  isProcessing: boolean;
}

export function WaveformVisualizer({
  stream,
  isRecording,
  isProcessing,
}: WaveformVisualizerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animationId = 0;
    let audioCtx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let dataArray: Uint8Array<ArrayBuffer> | null = null;

    if (isRecording && stream) {
      try {
        audioCtx = new AudioContext();
        const source = audioCtx.createMediaStreamSource(stream);
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 128;
        analyser.smoothingTimeConstant = 0.82;
        source.connect(analyser);
        dataArray = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
      } catch {
        analyser = null;
      }
    }

    const barCount = 48;
    let phase = 0;

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== Math.floor(rect.width * dpr) || canvas.height !== Math.floor(rect.height * dpr)) {
        canvas.width = Math.floor(rect.width * dpr);
        canvas.height = Math.floor(rect.height * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = rect.width;
      const h = rect.height;
      ctx.clearRect(0, 0, w, h);

      const gap = 4;
      const barWidth = Math.max(2, (w - gap * (barCount - 1)) / barCount);
      const midY = h / 2;

      if (analyser && dataArray && isRecording) {
        analyser.getByteFrequencyData(dataArray);
      }

      phase += isProcessing ? 0.11 : 0.04;

      for (let i = 0; i < barCount; i++) {
        let normalized = 0.08;

        if (isRecording && dataArray) {
          const binIdx = Math.min(
            dataArray.length - 1,
            Math.floor((i / barCount) * (dataArray.length * 0.75))
          );
          normalized = Math.max(0.08, dataArray[binIdx] / 255);
        } else if (isProcessing) {
          const wave = Math.sin(phase + i * 0.35) * 0.5 + 0.5;
          normalized = 0.14 + wave * 0.45;
        } else {
          // Subtle idle acoustic floor
          const edgeFade = Math.sin((i / (barCount - 1)) * Math.PI);
          normalized = 0.06 + edgeFade * 0.08;
        }

        const barHeight = Math.max(4, normalized * (h - 14));
        const x = i * (barWidth + gap);
        const y = midY - barHeight / 2;

        if (isRecording) {
          ctx.fillStyle = normalized > 0.45 ? "#f59e0b" : "#d97706";
        } else if (isProcessing) {
          ctx.fillStyle = "#38bdf8";
        } else {
          ctx.fillStyle = "#27272a";
        }

        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barHeight, 999);
        ctx.fill();
      }

      animationId = requestAnimationFrame(draw);
    };

    draw();

    return () => {
      cancelAnimationFrame(animationId);
      if (audioCtx) {
        audioCtx.close().catch(() => {});
      }
    };
  }, [stream, isRecording, isProcessing]);

  return (
    <div className="relative flex h-24 w-full items-center justify-center overflow-hidden rounded-xl border border-zinc-800/80 bg-surface-950/90 px-4">
      <canvas ref={canvasRef} className="h-full w-full" aria-label="Audio waveform visualizer" />
      <div className="pointer-events-none absolute right-3 top-2.5 flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider">
        {isRecording ? (
          <span className="flex items-center gap-1.5 text-amber-400">
            <span className="h-2 w-2 animate-pulse rounded-full bg-amber-400" />
            Live Mic
          </span>
        ) : isProcessing ? (
          <span className="flex items-center gap-1.5 text-sky-400">
            <span className="h-2 w-2 animate-ping rounded-full bg-sky-400" />
            Transcribing
          </span>
        ) : (
          <span className="text-zinc-500">16 kHz Mono Ready</span>
        )}
      </div>
    </div>
  );
}

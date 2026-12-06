import type { HealthResponse, TranscribeResponse } from "@/types/asr";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, {
    method: "GET",
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

export async function transcribeAudio(params: {
  audioBlob: Blob;
  filename: string;
  compareBase: boolean;
  normalizeOutput: boolean;
}): Promise<TranscribeResponse> {
  const form = new FormData();
  form.append("file", params.audioBlob, params.filename);
  form.append("compare_base", String(params.compareBase));
  form.append("normalize_output", String(params.normalizeOutput));

  const res = await fetch(`${API_BASE}/transcribe`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    let detail = `Transcription failed (HTTP ${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // keep default message
    }
    throw new Error(detail);
  }

  return res.json();
}

export function getApiBaseUrl(): string {
  return API_BASE;
}

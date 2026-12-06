export interface HealthResponse {
  status: string;
  device: string;
  base_model: string;
  adapter_path: string;
  adapter_loaded: boolean;
  model_mode: string;
  ffmpeg_available: boolean;
}

export interface TranscribeResponse {
  hinglish_transcript: string;
  base_whisper_transcript: string | null;
  inference_time_ms: number;
  base_inference_time_ms: number | null;
  audio_duration_s: number;
  rtf: number;
  adapter_loaded: boolean;
  device: string;
  chunks_processed: number;
  model_mode: string;
}

export interface HistoryEntry {
  id: string;
  timestamp: string;
  sourceLabel: string;
  result: TranscribeResponse;
}

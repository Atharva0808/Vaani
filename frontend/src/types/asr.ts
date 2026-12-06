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

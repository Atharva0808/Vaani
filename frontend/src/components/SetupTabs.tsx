"use client";

import { useState } from "react";

const SNIPPETS = {
  local: {
    label: "1 · Run locally (PowerShell)",
    code: `# Terminal 1 — FastAPI Whisper server (http://localhost:8000)
cd d:\\Vaani
python -m venv .venv
.\\.venv\\Scripts\\pip install -r requirements.txt
.\\.venv\\Scripts\\python -m uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Next.js web studio (http://localhost:3000)
cd d:\\Vaani\\frontend
npm run dev`,
  },
  colab: {
    label: "2 · Unzip Colab T4 weights",
    code: `# After running notebooks/train_hinglish_whisper_lora.ipynb on Colab T4,
# extract the downloaded LoRA zip into artifacts/:

Expand-Archive \`
  -Path "$env:USERPROFILE\\Downloads\\vaani-whisper-small-hinglish-lora.zip" \`
  -DestinationPath "d:\\Vaani\\artifacts\\whisper-small-hinglish-lora" \`
  -Force`,
  },
} as const;

export function SetupTabs() {
  const [tab, setTab] = useState<keyof typeof SNIPPETS>("local");
  const [copied, setCopied] = useState(false);

  const active = SNIPPETS[tab];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(active.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore
    }
  };

  return (
    <div className="overflow-hidden rounded-[22px] bg-deck text-[#FAF8F4] shadow-deck">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-deck-line px-4 py-3 sm:px-6">
        <div className="flex items-center gap-1 text-[13px]">
          {(Object.keys(SNIPPETS) as Array<keyof typeof SNIPPETS>).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setTab(key)}
              className={`rounded-full px-3.5 py-1 font-medium transition-colors ${
                tab === key
                  ? "bg-deck-raised text-white"
                  : "text-[#8A857D] hover:text-[#D4CFC7]"
              }`}
            >
              {SNIPPETS[key].label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={handleCopy}
          className="rounded-full border border-deck-line px-3 py-1 text-[12px] text-[#D4CFC7] transition-colors hover:border-[#46433E] hover:text-white"
        >
          {copied ? "Copied" : "Copy commands"}
        </button>
      </div>

      <pre className="overflow-x-auto p-5 font-mono text-[13px] leading-[1.75] text-[#E6E1D8] sm:px-6">
        <code>{active.code}</code>
      </pre>
    </div>
  );
}

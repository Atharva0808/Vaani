import { LiveTranscriber } from "@/components/LiveTranscriber";
import { SetupTabs } from "@/components/SetupTabs";
import { VaaniMark } from "@/components/VaaniMark";

const REAL_WORLD_CARDS = [
  {
    channel: "#eng-releases · Slack",
    broken: "स्टेजिंग पे बिल्ड फट गया है लॉग्स चेक करो",
    clean: "staging pe build phat gaya hai logs check karo",
    why: "Tech nouns stay intact in English instead of turning into Devanagari.",
  },
  {
    channel: "Voice note · WhatsApp",
    broken: "Main cab may who ten minute may office punch raha who",
    clean: "main cab mein hoon das minute mein office pahunch raha hoon",
    why: "No embarrassing English homophones when Whisper guesses the wrong language.",
  },
  {
    channel: "Sprint notes · Notion",
    broken: "क्यू थ्री रोडमैप का स्कोप आज फ्रीज़ करना पड़ेगा",
    clean: "q3 roadmap ka scope aaj freeze karna padega",
    why: "Searchable, skimmable Latin script you can paste straight into docs.",
  },
];

const PIPELINE_STEPS = [
  {
    step: "01",
    name: "16 kHz Mono Decode",
    detail: "WebM, MP3, OGG & WAV normalized via soundfile + bundled ffmpeg.",
  },
  {
    step: "02",
    name: "SpecAugment Masking",
    detail: "Time & frequency masking hardens the encoder for noisy Indian mics.",
  },
  {
    step: "03",
    name: "Whisper-Small + LoRA",
    detail: "Rank-16 adapters on q_proj & v_proj train just 0.72% of 244M weights.",
  },
  {
    step: "04",
    name: "Schwa-Deleted Hinglish",
    detail: "karna instead of karana, kal instead of kala — natural texting spelling.",
  },
];

const FAQS = [
  {
    q: "Why do I train on Google Colab instead of my laptop?",
    a: "Fine-tuning Whisper-small across thousands of audio clips on a laptop CPU takes hours. Google Colab gives you a free NVIDIA T4 GPU (16 GB VRAM) that finishes all 1,500 FP16 LoRA steps in ~25–35 minutes and downloads a tiny ~15 MB zip.",
  },
  {
    q: "Does the app still work before I finish Colab training?",
    a: "Yes. If artifacts/whisper-small-hinglish-lora/ is empty, the FastAPI server automatically starts in preview mode using base openai/whisper-small + Vaani's Hinglish normalizer so you can test your microphone end-to-end immediately.",
  },
  {
    q: "How does side-by-side comparison avoid doubling RAM or GPU memory?",
    a: "Vaani loads Whisper-small once with PEFT and uses disable_adapter() for the stock Whisper pass, then enables the LoRA adapter for the Hinglish pass — zero duplicate backbone weights in memory.",
  },
  {
    q: "What happens if I upload a voice note longer than 30 seconds?",
    a: "Whisper's native window is 30 seconds. Vaani slices longer audio into overlapping 28-second chunks (3-second stride) and deduplicates overlapping boundary words seamlessly.",
  },
];

export default function HomePage() {
  return (
    <div className="flex min-h-screen flex-col bg-paper">
      {/* Top Dotted Studio Zone */}
      <div className="paper-grid border-b border-rule/80 pb-16 sm:pb-24">
        {/* Header */}
        <header className="mx-auto flex w-full max-w-[1060px] items-center justify-between px-5 py-5 sm:px-8">
          <a
            href="#"
            className="inline-flex items-center gap-2.5 outline-none"
            aria-label="Vaani home"
          >
            <VaaniMark size={30} />
            <span className="text-[19px] font-semibold tracking-[-0.03em] text-ink">
              vaani
            </span>
          </a>

          <nav className="flex items-center gap-1 text-[14.5px] font-medium text-ink-secondary">
            <a
              href="#why"
              className="hidden rounded-full px-3.5 py-1.5 transition-colors hover:bg-paper-warm hover:text-ink sm:inline-block"
            >
              why hinglish
            </a>
            <a
              href="#architecture"
              className="hidden rounded-full px-3.5 py-1.5 transition-colors hover:bg-paper-warm hover:text-ink sm:inline-block"
            >
              architecture
            </a>
            <a
              href="#setup"
              className="hidden rounded-full px-3.5 py-1.5 transition-colors hover:bg-paper-warm hover:text-ink sm:inline-block"
            >
              setup
            </a>
            <a
              href="#faq"
              className="hidden rounded-full px-3.5 py-1.5 transition-colors hover:bg-paper-warm hover:text-ink md:inline-block"
            >
              questions
            </a>
            <a
              href="#studio"
              className="ml-2 inline-flex h-9 items-center gap-2 rounded-full bg-ink px-4 text-[14px] font-medium text-paper transition-transform hover:bg-ink/90 active:scale-[0.98]"
            >
              <span className="h-2 w-2 rounded-full bg-vermilion" />
              <span>Try recorder</span>
            </a>
          </nav>
        </header>

        {/* Hero */}
        <section className="mx-auto mt-8 max-w-[1060px] px-5 sm:mt-14 sm:px-8">
          <div className="mx-auto max-w-[780px] text-center animate-rise">
            <h1 className="text-[38px] font-semibold leading-[1.12] tracking-[-0.038em] text-ink sm:text-[58px]">
              <span className="block">Speak Hindi and English together.</span>
              <span className="mt-3 inline-block rounded-xl bg-marker px-3.5 py-1 font-serif font-normal italic leading-[1.08] tracking-normal">
                Get clean Hinglish out.
              </span>
            </h1>

            <p className="mx-auto mt-5 max-w-[54ch] text-[17px] leading-[1.6] text-ink-secondary sm:text-[18px]">
              Stock Whisper panics when Indians code-switch — spitting out
              unreadable Devanagari or broken English homophones. Vaani
              fine-tunes <code className="font-mono text-[15px] text-ink">whisper-small</code>{" "}
              with LoRA so voice notes land ready to paste.
            </p>
          </div>

          {/* Centerpiece Hardware Recorder + Twin Paper Sheets */}
          <div className="mt-10 sm:mt-12 animate-rise">
            <LiveTranscriber />
          </div>
        </section>
      </div>

      <main className="mx-auto w-full max-w-[1060px] flex-1 px-5 py-20 sm:px-8 sm:py-28">
        {/* Section 1: Where Stock Speech-to-Text Breaks */}
        <section id="why">
          <div className="max-w-[560px]">
            <h2 className="text-[28px] font-semibold leading-[1.15] tracking-[-0.03em] text-ink sm:text-[36px]">
              Built for how you actually message, code, and ship.
            </h2>
            <p className="mt-3 text-[16px] leading-[1.6] text-ink-secondary">
              Nobody types <span className="font-mono text-[14px]">डिप्लॉयमेंट</span> in
              a pull request. Vaani keeps Hindi grammar natural and English tech
              vocabulary untouched.
            </p>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-4 md:grid-cols-3">
            {REAL_WORLD_CARDS.map((card) => (
              <div
                key={card.channel}
                className="flex flex-col justify-between rounded-[22px] bg-paper-card p-6 shadow-card"
              >
                <div>
                  <span className="font-mono text-[12px] text-ink-muted">
                    {card.channel}
                  </span>

                  <div className="mt-4 rounded-xl bg-paper p-3.5">
                    <span className="text-[11px] font-medium text-ink-muted">
                      Stock Whisper
                    </span>
                    <p className="mt-1 text-[14px] leading-[1.5] text-ink-secondary line-through decoration-vermilion/45">
                      {card.broken}
                    </p>
                  </div>

                  <div className="mt-2.5 rounded-xl border border-rule bg-paper-card p-3.5">
                    <span className="text-[11px] font-semibold text-ink">
                      Vaani
                    </span>
                    <p className="mt-1 text-[15px] font-semibold leading-[1.5] text-ink">
                      {card.clean}
                    </p>
                  </div>
                </div>

                <p className="mt-4 text-[13px] leading-[1.5] text-ink-secondary">
                  {card.why}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Section 2: Architecture Blueprint */}
        <section id="architecture" className="mt-24 sm:mt-32">
          <div className="rounded-[26px] bg-paper-card p-6 shadow-card sm:p-10">
            <div className="flex flex-col justify-between gap-6 border-b border-rule pb-8 lg:flex-row lg:items-end">
              <div className="max-w-[520px]">
                <h2 className="text-[26px] font-semibold leading-[1.15] tracking-[-0.03em] text-ink sm:text-[34px]">
                  244M backbone.{" "}
                  <span className="font-serif font-normal italic">
                    Only 1.77M trained.
                  </span>
                </h2>
                <p className="mt-2.5 text-[15.5px] leading-[1.6] text-ink-secondary">
                  Engineered specifically to fit inside Google Colab&apos;s free
                  16 GB T4 GPU in FP16 with gradient checkpointing and automatic
                  checkpoint resume.
                </p>
              </div>

              {/* Key Engineering Numbers */}
              <div className="grid grid-cols-3 gap-6 sm:gap-10">
                <div>
                  <div className="font-mono text-[22px] font-semibold tabular-nums tracking-tight text-ink sm:text-[26px]">
                    0.72%
                  </div>
                  <div className="mt-0.5 text-[12.5px] text-ink-muted">
                    LoRA params (r=16)
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[22px] font-semibold tabular-nums tracking-tight text-ink sm:text-[26px]">
                    16 GB
                  </div>
                  <div className="mt-0.5 text-[12.5px] text-ink-muted">
                    Free Colab T4 VRAM
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[22px] font-semibold tabular-nums tracking-tight text-ink sm:text-[26px]">
                    &gt;30s
                  </div>
                  <div className="mt-0.5 text-[12.5px] text-ink-muted">
                    Chunked long audio
                  </div>
                </div>
              </div>
            </div>

            {/* 4-Stage Schematic */}
            <div className="mt-8 grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
              {PIPELINE_STEPS.map((s) => (
                <div key={s.step} className="flex flex-col">
                  <span className="font-mono text-[12px] font-medium text-vermilion">
                    {s.step}
                  </span>
                  <h3 className="mt-1.5 text-[15.5px] font-semibold tracking-[-0.01em] text-ink">
                    {s.name}
                  </h3>
                  <p className="mt-1.5 text-[13.5px] leading-[1.55] text-ink-secondary">
                    {s.detail}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Section 3: Local & Colab Setup */}
        <section id="setup" className="mt-24 sm:mt-32">
          <div className="mb-7 max-w-[560px]">
            <h2 className="text-[28px] font-semibold leading-[1.15] tracking-[-0.03em] text-ink sm:text-[34px]">
              Self-hosted on your Windows machine.
            </h2>
            <p className="mt-2.5 text-[15.5px] leading-[1.6] text-ink-secondary">
              No external speech API keys or per-minute billing. Train once on
              Colab, drop the adapter folder into{" "}
              <code className="font-mono text-[14px] text-ink">artifacts/</code>,
              and run offline.
            </p>
          </div>

          <SetupTabs />
        </section>

        {/* Section 4: Questions / FAQ */}
        <section id="faq" className="mt-24 sm:mt-32">
          <h2 className="text-[28px] font-semibold leading-[1.15] tracking-[-0.03em] text-ink sm:text-[34px]">
            Common questions
          </h2>

          <div className="mt-6 divide-y divide-rule border-y border-rule">
            {FAQS.map((item) => (
              <details key={item.q} className="faq-item group py-5">
                <summary className="flex cursor-pointer items-center justify-between gap-4 text-[16.5px] font-medium text-ink select-none">
                  <span>{item.q}</span>
                  <span className="font-mono text-[20px] leading-none text-ink-muted transition-transform duration-200 group-open:rotate-45">
                    +
                  </span>
                </summary>
                <p className="mt-3 max-w-[68ch] text-[15px] leading-[1.65] text-ink-secondary">
                  {item.a}
                </p>
              </details>
            ))}
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-rule bg-paper-warm/50">
        <div className="mx-auto flex w-full max-w-[1060px] flex-wrap items-center justify-between gap-4 px-5 py-7 text-[13.5px] text-ink-muted sm:px-8">
          <div className="flex items-center gap-2.5">
            <VaaniMark size={22} />
            <span className="font-semibold text-ink">vaani</span>
            <span>·</span>
            <span>Open-source Hinglish ASR</span>
          </div>

          <div className="flex items-center gap-4 font-mono text-[12px]">
            <span>openai/whisper-small + lora</span>
            <span>·</span>
            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="text-ink-secondary transition-colors hover:text-ink"
            >
              fastapi docs ↗
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

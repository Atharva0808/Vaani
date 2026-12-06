import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        serif: ["var(--font-serif)", "Georgia", "serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      colors: {
        paper: {
          DEFAULT: "#FAF8F4",
          warm: "#F3EFE7",
          card: "#FFFFFF",
        },
        deck: {
          DEFAULT: "#161514",
          raised: "#21201E",
          line: "#2E2C29",
        },
        ink: {
          DEFAULT: "#141311",
          secondary: "#57534E",
          muted: "#8A857D",
        },
        rule: {
          DEFAULT: "#E6E1D8",
          strong: "#D4CEC3",
        },
        vermilion: {
          DEFAULT: "#E5482E",
          hover: "#D13B22",
        },
        marker: {
          DEFAULT: "#FFF0B3",
        },
      },
      boxShadow: {
        card: "0 1px 2px rgba(20, 19, 17, 0.04), 0 10px 28px -10px rgba(20, 19, 17, 0.07), 0 0 0 1px rgba(20, 19, 17, 0.07)",
        deck: "0 20px 44px -16px rgba(20, 19, 17, 0.24), 0 2px 6px rgba(20, 19, 17, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
      },
    },
  },
  plugins: [],
};

export default config;

import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        vg: {
          bg: "#F8F9FF",
          surface: "#FFFFFF",
          surfaceLow: "#EFF4FF",
          surfaceContainer: "#E5EEFF",
          ink: "#0B1C30",
          muted: "#434655",
          outline: "#747686",
          border: "#C4C5D7",
          primary: "#0037B0",
          primaryHover: "#1D4ED8",
          pass: "#006A61",
          passBg: "#CCFBF1",
          passInk: "#004D46",
          defect: "#BA1A1A",
          defectBg: "#FFDAD6",
          defectInk: "#93000A",
          uncertain: "#B45309",
          uncertainBg: "#FEF3C7",
          uncertainInk: "#78350F",
        },
      },
      fontFamily: {
        headline: ["var(--font-space-grotesk)", "sans-serif"],
        body: ["var(--font-instrument-sans)", "sans-serif"],
        mono: ["var(--font-space-mono)", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;

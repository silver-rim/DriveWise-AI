/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./app/**/*.{js,jsx}",
    "./components/**/*.{js,jsx}",
  ],
  theme: {
    extend: {
      colors: {
        asphalt: {
          950: "#05070c",
          900: "#0a0e17",
          850: "#0d1220",
          800: "#111827",
          700: "#1a2333",
          600: "#26324a",
          500: "#374761",
        },
        amber: {
          400: "#ffb547",
          500: "#f59e0b",
          600: "#d97706",
        },
        teal: {
          400: "#2dd4bf",
          500: "#14b8a6",
          600: "#0d9488",
        },
        danger: {
          400: "#f87171",
          500: "#ef4444",
          600: "#dc2626",
        },
      },
      fontFamily: {
        display: ["var(--font-display)", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        glow: "0 0 20px rgba(45, 212, 191, 0.25)",
        "glow-amber": "0 0 20px rgba(245, 158, 11, 0.25)",
        "glow-danger": "0 0 20px rgba(239, 68, 68, 0.3)",
      },
    },
  },
  plugins: [],
};

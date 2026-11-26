import { Orbitron, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const display = Orbitron({
  subsets: ["latin"],
  weight: ["500", "700", "900"],
  variable: "--font-display",
});

const mono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "700"],
  variable: "--font-mono",
});

export const metadata = {
  title: "DriveWise AI — Driving Behavior Explainer",
  description: "ML + LLM driver risk scoring, explanation, and coaching.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${display.variable} ${mono.variable}`}>
      <body className="min-h-screen bg-asphalt-950 text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}

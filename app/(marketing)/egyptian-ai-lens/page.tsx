"use client"

import { useState } from "react"

import {
  ArtworkHint,
  EgyptianAIAnalyzer,
  ModelTier,
} from "./components/egyptian-ai-analyzer"

const TIERS: { tier: ModelTier; label: string; note: string }[] = [
  {
    tier: "flash-lite",
    label: "Flash-Lite",
    note: "Gemini 3.5 Flash-Lite · answers in a few seconds (recommended)",
  },
  {
    tier: "flash-low",
    label: "Flash · low",
    note: "Gemini 3.8 Flash, low thinking · larger model, slower",
  },
  {
    tier: "flash-medium",
    label: "Flash · medium",
    note: "Gemini 3.8 Flash, medium thinking · most reasoning, slowest",
  },
]

const HINTS: { value: ArtworkHint | ""; label: string }[] = [
  { value: "", label: "Not sure / let the model decide" },
  { value: "wall_painting", label: "Wall painting" },
  { value: "relief", label: "Relief (carved, often painted)" },
  { value: "statue", label: "Statue" },
  { value: "stela", label: "Stela" },
  { value: "papyrus", label: "Papyrus" },
  { value: "coffin_or_sarcophagus", label: "Coffin or sarcophagus" },
  { value: "jewelry_or_small_object", label: "Jewelry or small object" },
  { value: "architecture", label: "Architecture" },
  { value: "other", label: "Other" },
]

export default function EgyptianAILensPage() {
  const [tier, setTier] = useState<ModelTier>("flash-lite")
  const [hint, setHint] = useState<ArtworkHint | "">("")

  return (
    <div className="container mx-auto max-w-4xl px-4 py-8">
      <div className="space-y-8">
        {/* Header Section */}
        <div className="space-y-4 text-center">
          <h1 className="text-4xl font-bold tracking-tight">
            🏺 Egyptian AI Lens
          </h1>
          <p className="mx-auto max-w-2xl text-xl text-muted-foreground">
            Upload a photo of an Egyptian tomb painting, relief, statue or
            inscription. The model identifies who is depicted, when it was made,
            where it is, and what the text says, as structured, validated data.
          </p>
        </div>

        {/* What You'll Get */}
        <div className="space-y-3 rounded-lg border bg-card p-6">
          <h2 className="text-lg font-semibold">AI Analysis Includes:</h2>
          <div className="grid gap-4 text-sm md:grid-cols-3">
            <div className="space-y-2">
              <h3 className="font-medium">Figure Identification</h3>
              <p className="text-muted-foreground">
                Gods, kings, queens and officials, each with the iconographic
                evidence behind the identification (crowns, animal heads,
                cartouches).
              </p>
            </div>
            <div className="space-y-2">
              <h3 className="font-medium">Site Identification</h3>
              <p className="text-muted-foreground">
                Names the specific monument (e.g. Tomb of Nefertari, QV66) when
                its decoration is distinctive, and says so when the site cannot
                be determined.
              </p>
            </div>
            <div className="space-y-2">
              <h3 className="font-medium">Period &amp; Inscriptions</h3>
              <p className="text-muted-foreground">
                The historical period and dynasty, whether legible text is
                present, and the gist of what it says.
              </p>
            </div>
          </div>
        </div>

        {/* Analysis Settings & Technical Details - Two Column Layout */}
        <div className="grid gap-6 md:grid-cols-2">
          {/* Analysis Settings */}
          <div className="space-y-3 rounded-lg border bg-card p-6">
            <h2 className="text-lg font-semibold">Analysis Settings</h2>
            <div className="space-y-4">
              {/* Model Setting */}
              <div className="space-y-2">
                <label className="text-sm font-medium text-muted-foreground">
                  Model
                </label>
                <div className="flex gap-1">
                  {TIERS.map((t) => (
                    <button
                      key={t.tier}
                      type="button"
                      onClick={() => setTier(t.tier)}
                      className={`flex-1 rounded border px-2 py-1 text-xs transition-colors ${
                        tier === t.tier
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-input hover:bg-accent"
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
                <p className="text-xs text-muted-foreground">
                  {TIERS.find((t) => t.tier === tier)?.note}
                </p>
                {tier !== "flash-lite" && (
                  <p className="text-xs text-muted-foreground">
                    If Gemini 3.8 Flash is overloaded, the answer comes from
                    Flash-Lite and the result says so.
                  </p>
                )}
              </div>

              {/* Artwork Hint */}
              <div className="space-y-2">
                <label className="text-sm font-medium text-muted-foreground">
                  What is it? (optional hint)
                </label>
                <select
                  value={hint}
                  onChange={(e) => setHint(e.target.value as ArtworkHint | "")}
                  className="w-full rounded border border-input bg-background px-2 py-1 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                >
                  {HINTS.map((h) => (
                    <option key={h.value} value={h.value}>
                      {h.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Technical Details */}
          <div className="space-y-3 rounded-lg border bg-card p-6">
            <h2 className="text-lg font-semibold">
              🔧 Technical Implementation
            </h2>
            <div className="space-y-3">
              <p className="text-sm text-muted-foreground">
                How it works: Gemini with structured output, a Python API on
                Vercel, a hand-labelled evaluation dataset, and a comparison of
                three Gemini models on accuracy, latency, availability and cost.
              </p>
              <div className="flex flex-col gap-3">
                <a
                  href="/blog/egyptian-ai-lens-architecture"
                  className="inline-flex items-center justify-center rounded-lg border border-primary/20 bg-primary/10 px-4 py-2 text-sm font-medium text-primary transition-colors hover:bg-primary/20"
                >
                  📚 Read Technical Blog Post
                </a>
                <a
                  href="https://github.com/jere1882/egyptianArtAnalyzer"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center justify-center rounded-lg border border-border bg-muted px-4 py-2 text-sm font-medium text-muted-foreground transition-colors hover:bg-muted/80"
                >
                  🔗 View Source Code
                </a>
              </div>
            </div>
          </div>
        </div>

        <EgyptianAIAnalyzer tier={tier} hint={hint || null} />
      </div>
    </div>
  )
}

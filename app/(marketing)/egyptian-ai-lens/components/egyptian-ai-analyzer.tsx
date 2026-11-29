"use client"

import { useEffect, useRef, useState } from "react"
import {
  AlertCircle,
  CheckCircle,
  FileImage,
  Loader2,
  Upload,
} from "lucide-react"

// UI Components
const Button = ({
  children,
  onClick,
  disabled,
  variant = "default",
  className = "",
}) => {
  const baseClass =
    "px-4 py-2 rounded-lg font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-offset-2"
  const variants = {
    default:
      "bg-primary text-primary-foreground hover:bg-primary/90 focus:ring-primary",
    outline:
      "border border-input hover:bg-accent hover:text-accent-foreground focus:ring-accent",
  }
  return (
    <button
      className={`${baseClass} ${variants[variant]} ${
        disabled ? "cursor-not-allowed opacity-50" : ""
      } ${className}`}
      onClick={onClick}
      disabled={disabled}
    >
      {children}
    </button>
  )
}

const Progress = ({ value, className = "" }) => (
  <div className={`h-2 w-full rounded-full bg-secondary ${className}`}>
    <div
      className="h-2 rounded-full bg-primary transition-all"
      style={{ width: `${value}%` }}
    />
  </div>
)

const Alert = ({ children, variant = "default", className = "" }) => {
  const variants = {
    default: "border-border text-foreground",
    destructive: "border-destructive/50 text-destructive bg-destructive/5",
  }
  return (
    <div className={`rounded-lg border p-4 ${variants[variant]} ${className}`}>
      {children}
    </div>
  )
}

const Card = ({ children, className = "" }) => (
  <div
    className={`rounded-lg border bg-card text-card-foreground shadow-sm ${className}`}
  >
    {children}
  </div>
)

// Mirrors the API contract of github.com/jere1882/egyptianArtAnalyzer (schemas.py, api.py)
export type ModelTier = "flash-lite" | "flash-low" | "flash-medium"
export type ArtworkHint =
  | "wall_painting"
  | "relief"
  | "statue"
  | "stela"
  | "papyrus"
  | "coffin_or_sarcophagus"
  | "jewelry_or_small_object"
  | "architecture"
  | "other"

interface Figure {
  evidence: string
  name: string
  kind: "deity" | "king" | "queen" | "private_person" | "other"
  position: string
}

interface ArtAnalysis {
  artwork_type: string
  figures: Figure[]
  period: string
  dating: string | null
  site: string | null
  inscription: { present: boolean; translation: string | null }
  interesting_detail: string
}

interface AnalyzeResponse {
  analysis: ArtAnalysis
  meta: {
    requested_tier: ModelTier
    served_tier: ModelTier
    model: string
    thinking_level: string | null
    fallback: { from_tier: ModelTier; reason: string } | null
    attempts: number
    latency_ms: number
    usage: {
      prompt_tokens: number
      output_tokens: number
      thinking_tokens: number
    }
  }
}

interface AnalysisResult {
  data?: AnalyzeResponse
  error?: string
}

const API_URL =
  process.env.NEXT_PUBLIC_EGYPTIAN_API_URL || "http://localhost:8000"
const MAX_SIDE = 1536 // the API re-encodes to this anyway; keeps uploads far below 4.5 MB

const ERROR_MESSAGES: Record<string, string> = {
  rate_limited:
    "The model is receiving too many requests right now. Please try again in a minute.",
  upstream_unavailable:
    "The model is temporarily unavailable. Please try again shortly, or pick Flash-Lite.",
  upstream_error: "The model could not analyse this image. Try another photo.",
  invalid_image: "That file could not be read as an image.",
  image_too_large: "The image is too large. Try a smaller photo.",
  not_configured: "The analysis service is not configured yet.",
}

const nice = (s: string) => s.replaceAll("_", " ")

interface EgyptianAIAnalyzerProps {
  tier: ModelTier
  hint: ArtworkHint | null
}

export function EgyptianAIAnalyzer({ tier, hint }: EgyptianAIAnalyzerProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [state, setState] = useState<
    "idle" | "uploading" | "analyzing" | "completed" | "error"
  >("idle")
  const [progress, setProgress] = useState(0)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [selectedSample, setSelectedSample] = useState<string | null>(null)
  const outcomeRef = useRef<HTMLDivElement>(null)

  // The answer renders below the image, often off-screen on phones: bring it into view.
  useEffect(() => {
    if (state === "completed" || state === "error") {
      outcomeRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })
    }
  }, [state])

  // Downscale in the browser before upload: phone photos are often 5-10 MB, above the
  // serverless request limit, and the model needs no more than ~1500 px anyway.
  const toUploadBase64 = async (file: File): Promise<string> => {
    const bitmap = await createImageBitmap(file)
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height))
    const canvas = document.createElement("canvas")
    canvas.width = Math.round(bitmap.width * scale)
    canvas.height = Math.round(bitmap.height * scale)
    canvas
      .getContext("2d")
      ?.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL("image/jpeg", 0.9).split(",")[1]
  }

  // Sample images for demo
  const sampleImages = [
    {
      id: "vok1",
      src: "/sample-egyptian-images/VoK.jpg",
      alt: "Egypt vacation photo 1",
      title: "Egypt Photo 1",
    },
    {
      id: "vok2",
      src: "/sample-egyptian-images/VoK2.jpg",
      alt: "Egypt vacation photo 2",
      title: "Egypt Photo 2",
    },
    {
      id: "vok3",
      src: "/sample-egyptian-images/VoK3.jpg",
      alt: "Egypt vacation photo 3",
      title: "Egypt Photo 3",
    },
    {
      id: "vok4",
      src: "/sample-egyptian-images/VoK4.jpg",
      alt: "Egypt vacation photo 4",
      title: "Egypt Photo 4",
    },
    {
      id: "vok5",
      src: "/sample-egyptian-images/VoK5.jpg",
      alt: "Egypt vacation photo 5",
      title: "Egypt Photo 5",
    },
    {
      id: "vok6",
      src: "/sample-egyptian-images/VoK6.jpg",
      alt: "Egypt vacation photo 6",
      title: "Egypt Photo 6",
    },
    {
      id: "vok7",
      src: "/sample-egyptian-images/VoK7.jpg",
      alt: "Egypt vacation photo 7",
      title: "Egypt Photo 7",
    },
    {
      id: "vok8",
      src: "/sample-egyptian-images/VoK8.jpg",
      alt: "Egypt vacation photo 8",
      title: "Egypt Photo 8",
    },
  ]

  const handleSampleSelect = async (sampleSrc: string, sampleId: string) => {
    try {
      // Fetch the sample image
      const response = await fetch(sampleSrc)
      const blob = await response.blob()

      // Create a File object from the blob
      const file = new File([blob], `sample-${sampleId}.jpg`, {
        type: "image/jpeg",
      })

      setSelectedFile(file)
      setPreviewUrl(sampleSrc)
      setSelectedSample(sampleId)
      setState("idle")
      setResult(null)
      setProgress(0)
    } catch (error) {
      console.error("Error loading sample image:", error)
      // Fallback: just set the preview URL for display
      setSelectedFile(null)
      setPreviewUrl(sampleSrc)
      setSelectedSample(sampleId)
      setState("idle")
      setResult(null)
      setProgress(0)
    }
  }

  const handleFileSelect = (file: File) => {
    if (file && file.type.startsWith("image/")) {
      setSelectedFile(file)
      const url = URL.createObjectURL(file)
      setPreviewUrl(url)
      setSelectedSample(null) // Clear any selected sample
      setState("idle")
      setResult(null)
      setProgress(0)
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    const files = e.dataTransfer.files
    if (files.length > 0) {
      handleFileSelect(files[0])
    }
  }

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files
    if (files && files.length > 0) {
      handleFileSelect(files[0])
    }
  }

  const analyzeImage = async () => {
    if (!selectedFile && !selectedSample) return

    setState("uploading")
    setProgress(10)

    try {
      let fileToUpload = selectedFile

      // If we have a sample selected but no file (fetch failed), try to fetch it again
      if (selectedSample && !selectedFile && previewUrl) {
        try {
          const response = await fetch(previewUrl)
          const blob = await response.blob()
          fileToUpload = new File([blob], `sample-${selectedSample}.jpg`, {
            type: "image/jpeg",
          })
        } catch (error) {
          console.error("Could not fetch sample image:", error)
          setState("error")
          setResult({
            error:
              "Failed to load sample image. Please try uploading your own image.",
          })
          return
        }
      }

      if (!fileToUpload) return

      setProgress(30)
      setState("analyzing")

      // Start progress simulation
      let currentProgress = 30
      let progressCompleted = false

      // Progress simulation: increment 1% per second for up to 60 seconds
      const progressInterval = setInterval(() => {
        if (progressCompleted) {
          clearInterval(progressInterval)
          return
        }

        currentProgress += 1
        if (currentProgress >= 95) {
          currentProgress = 95 // Cap at 95% until API call completes
        }
        setProgress(currentProgress)
      }, 1000) // Update every 1 second (1% per second)

      const imageBase64 = await toUploadBase64(fileToUpload)

      const response = await fetch(`${API_URL}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageBase64, model: tier, hint }),
      })

      // Stop progress simulation and complete
      progressCompleted = true
      clearInterval(progressInterval)

      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        throw new Error(
          ERROR_MESSAGES[body.code] ||
            body.message ||
            `Analysis failed (HTTP ${response.status})`
        )
      }

      const analysisResult: AnalyzeResponse = await response.json()

      setProgress(100)
      setState("completed")
      setResult({ data: analysisResult })
    } catch (error) {
      console.error("Analysis error:", error)
      setState("error")
      setResult({
        error:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred",
      })
    }
  }

  return (
    <div className="space-y-6">
      {/* Upload Area */}
      <Card className="p-6">
        {!previewUrl ? (
          // Show full upload area when no image selected
          <div
            className="rounded-lg border-2 border-dashed border-border p-8 text-center transition-colors hover:border-border/80 hover:bg-muted/20"
            onDrop={handleDrop}
            onDragOver={(e) => e.preventDefault()}
          >
            <div className="space-y-4">
              <FileImage className="mx-auto h-12 w-12 text-muted-foreground" />
              <div>
                <p className="text-lg font-medium">
                  Drop your Egyptian art image here
                </p>
                <p className="text-sm text-muted-foreground">
                  or click to browse
                </p>
              </div>
              <input
                type="file"
                accept="image/*"
                onChange={handleFileInput}
                className="hidden"
                id="file-upload"
              />
              <label htmlFor="file-upload">
                <div className="inline-flex cursor-pointer items-center rounded-lg border border-input px-4 py-2 font-medium transition-colors hover:bg-accent hover:text-accent-foreground focus:outline-none focus:ring-2 focus:ring-accent focus:ring-offset-2">
                  <Upload className="mr-2 h-4 w-4" />
                  Choose Image
                </div>
              </label>
            </div>
          </div>
        ) : (
          // Show compact area when image is selected
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold">Selected Image</h3>
              <div className="flex gap-2">
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileInput}
                  className="hidden"
                  id="file-change"
                />
                <label htmlFor="file-change">
                  <Button
                    variant="outline"
                    className="cursor-pointer"
                    onClick={() =>
                      document.getElementById("file-change")?.click()
                    }
                    disabled={false}
                  >
                    <Upload className="mr-2 h-4 w-4" />
                    Change Image
                  </Button>
                </label>
              </div>
            </div>

            <img
              src={previewUrl}
              alt="Preview"
              className="mx-auto max-h-96 rounded-lg border object-contain"
            />

            <div className="text-center">
              <Button
                onClick={analyzeImage}
                disabled={state === "uploading" || state === "analyzing"}
                className="px-8"
              >
                {state === "uploading" || state === "analyzing" ? (
                  <>
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    {state === "uploading" ? "Uploading..." : "Analyzing..."}
                  </>
                ) : (
                  "Analyze Egyptian Art"
                )}
              </Button>
            </div>

            {selectedSample && (
              <div className="text-center">
                <p className="text-sm text-muted-foreground">
                  Using sample:{" "}
                  {sampleImages.find((s) => s.id === selectedSample)?.title}
                </p>
              </div>
            )}
          </div>
        )}
      </Card>

      {/* Progress */}
      {(state === "uploading" || state === "analyzing") && (
        <Card className="p-4">
          <div className="space-y-2">
            <div className="flex justify-between text-sm">
              <span>
                {state === "uploading"
                  ? "Uploading image..."
                  : "AI analyzing Egyptian art..."}
              </span>
              <span>{progress}%</span>
            </div>
            <Progress value={progress} />
          </div>
        </Card>
      )}

      {/* Outcome: results or error, right under the image */}
      <div ref={outcomeRef} className="scroll-mt-20 space-y-6 empty:hidden">
        {state === "completed" && result?.data && (
          <Card className="p-6">
            <div className="space-y-6">
              <h3 className="flex items-center gap-2 text-lg font-semibold">
                <CheckCircle className="h-5 w-5 text-green-600 dark:text-green-400" />
                Analysis Results
              </h3>

              {result.data && <AnalysisView data={result.data} />}
            </div>
          </Card>
        )}

        {/* Error */}
        {(state === "error" || (result && result.error)) && (
          <Alert variant="destructive">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4" />
              <span className="font-medium">Analysis Failed</span>
            </div>
            <div className="mt-3 space-y-2">
              <p className="text-sm font-medium">Error Details:</p>
              <div className="rounded-lg border border-destructive/20 bg-destructive/10 p-3 text-sm">
                <pre className="overflow-x-auto whitespace-pre-wrap font-mono text-xs">
                  {result?.error ||
                    "Something went wrong during analysis. Please try again."}
                </pre>
              </div>
              <p className="text-xs text-muted-foreground">
                If this keeps happening, try Flash-Lite or a different photo.
              </p>
            </div>
          </Alert>
        )}
      </div>

      {/* Sample Gallery */}
      <Card className="p-6">
        <div className="space-y-4">
          <div className="text-center">
            <h3 className="mb-2 text-lg font-semibold">✨ Try Sample Images</h3>
            <p className="text-sm text-muted-foreground">
              Don&apos;t have Egyptian art handy? Try out samples from my 2023
              Egypt vacation
            </p>
          </div>

          {!previewUrl ? (
            <div className="grid grid-cols-2 gap-4 md:grid-cols-4 lg:grid-cols-4">
              {sampleImages.map((sample) => (
                <div
                  key={sample.id}
                  className={`cursor-pointer rounded-lg border-2 transition-all hover:border-primary hover:shadow-md ${
                    selectedSample === sample.id
                      ? "border-primary bg-primary/5"
                      : "border-border"
                  }`}
                  onClick={() => handleSampleSelect(sample.src, sample.id)}
                >
                  <div className="relative aspect-square overflow-hidden rounded-lg">
                    <img
                      src={sample.src}
                      alt={sample.alt}
                      className="h-full w-full object-cover"
                      onError={(e) => {
                        // Fallback for missing images - show a placeholder
                        const target = e.target as HTMLImageElement
                        target.src = `data:image/svg+xml,${encodeURIComponent(`
                          <svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">
                            <rect width="200" height="200" fill="currentColor" fill-opacity="0.1"/>
                            <text x="100" y="80" text-anchor="middle" fill="currentColor" fill-opacity="0.6" font-size="12">Egyptian Art</text>
                            <text x="100" y="100" text-anchor="middle" fill="currentColor" fill-opacity="0.6" font-size="12">Sample</text>
                            <text x="100" y="120" text-anchor="middle" fill="currentColor" fill-opacity="0.6" font-size="10">${sample.title}</text>
                          </svg>
                        `)}`
                      }}
                    />
                    {selectedSample === sample.id && (
                      <div className="absolute right-2 top-2 rounded-full bg-primary p-1 text-primary-foreground">
                        <CheckCircle className="h-4 w-4" />
                      </div>
                    )}
                  </div>
                  <div className="p-3">
                    <p className="text-center text-sm font-medium">
                      {sample.title}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="space-y-3 text-center">
              <p className="text-sm text-muted-foreground">
                Want to try a different sample? Click any image below:
              </p>
              <div className="grid grid-cols-4 gap-2 md:grid-cols-8">
                {sampleImages.map((sample) => (
                  <div
                    key={sample.id}
                    className={`cursor-pointer rounded border-2 transition-all hover:border-primary ${
                      selectedSample === sample.id
                        ? "border-primary bg-primary/5"
                        : "border-border"
                    }`}
                    onClick={() => handleSampleSelect(sample.src, sample.id)}
                  >
                    <div className="relative aspect-square overflow-hidden rounded">
                      <img
                        src={sample.src}
                        alt={sample.alt}
                        className="h-full w-full object-cover"
                        onError={(e) => {
                          const target = e.target as HTMLImageElement
                          target.src = `data:image/svg+xml,${encodeURIComponent(`
                            <svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">
                              <rect width="100" height="100" fill="currentColor" fill-opacity="0.1"/>
                              <text x="50" y="40" text-anchor="middle" fill="currentColor" fill-opacity="0.6" font-size="8">Egypt</text>
                              <text x="50" y="60" text-anchor="middle" fill="currentColor" fill-opacity="0.6" font-size="8">${sample.id}</text>
                            </svg>
                          `)}`
                        }}
                      />
                      {selectedSample === sample.id && (
                        <div className="absolute right-1 top-1 rounded-full bg-primary p-0.5 text-primary-foreground">
                          <CheckCircle className="h-3 w-3" />
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {!previewUrl && (
            <div className="pt-2 text-center">
              <p className="text-xs text-muted-foreground">
                Select a sample image above or upload your own Egyptian art
                image
              </p>
            </div>
          )}
        </div>
      </Card>
    </div>
  )
}

const KIND_LABEL: Record<Figure["kind"], string> = {
  deity: "deity",
  king: "king",
  queen: "queen",
  private_person: "private person",
  other: "figure",
}

function AnalysisView({ data }: { data: AnalyzeResponse }) {
  const { analysis: a, meta: m } = data
  return (
    <div className="space-y-6">
      {m.fallback && (
        <div className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-900/20 dark:text-amber-200">
          Gemini 3.8 Flash was unavailable ({nice(m.fallback.reason)}), so this
          answer comes from Flash-Lite.
        </div>
      )}

      <div className="grid gap-4 text-sm sm:grid-cols-3">
        <div className="rounded-lg bg-muted p-3">
          <div className="text-xs text-muted-foreground">Period</div>
          <div className="font-medium capitalize">{nice(a.period)}</div>
          {a.dating && (
            <div className="text-xs text-muted-foreground">{a.dating}</div>
          )}
        </div>
        <div className="rounded-lg bg-muted p-3">
          <div className="text-xs text-muted-foreground">Site</div>
          <div className="font-medium">
            {a.site || "Not identifiable from this photo"}
          </div>
        </div>
        <div className="rounded-lg bg-muted p-3">
          <div className="text-xs text-muted-foreground">Artwork</div>
          <div className="font-medium capitalize">{nice(a.artwork_type)}</div>
        </div>
      </div>

      {a.figures.length > 0 && (
        <div>
          <h4 className="mb-4 font-semibold">👑 Figures Identified</h4>
          <div className="space-y-4">
            {a.figures.map((f, i) => (
              <div
                key={i}
                className="rounded-lg border bg-gradient-to-r from-blue-50 to-purple-50 p-4 dark:from-blue-900/20 dark:to-purple-900/20"
              >
                <div className="flex items-center justify-between gap-2">
                  <h5 className="text-lg font-semibold">{f.name}</h5>
                  <div className="flex gap-1">
                    <span className="rounded-full border px-3 py-1 text-xs font-medium">
                      {KIND_LABEL[f.kind]}
                    </span>
                    <span className="rounded-full border px-3 py-1 text-xs font-medium text-muted-foreground">
                      {f.position}
                    </span>
                  </div>
                </div>
                <h6 className="mb-1 mt-2 text-sm font-medium text-muted-foreground">
                  How it was identified
                </h6>
                <p className="text-sm italic text-muted-foreground">
                  {f.evidence}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      <div>
        <h4 className="mb-2 font-semibold">📜 Inscription</h4>
        <p className="rounded-lg bg-muted p-4 text-sm">
          {a.inscription.present
            ? a.inscription.translation ||
              "Legible text is present, but no translation was given."
            : "No legible inscription in this photo."}
        </p>
      </div>

      <div>
        <h4 className="mb-2 font-semibold">🔍 Interesting Detail</h4>
        <p className="text-sm text-muted-foreground">{a.interesting_detail}</p>
      </div>

      <p className="border-t pt-3 text-xs text-muted-foreground">
        {m.model}
        {m.thinking_level
          ? ` · ${m.thinking_level.toLowerCase()} thinking`
          : ""}{" "}
        · {(m.latency_ms / 1000).toFixed(1)} s · {m.usage.prompt_tokens} in /{" "}
        {m.usage.output_tokens} out
        {m.usage.thinking_tokens
          ? ` / ${m.usage.thinking_tokens} thinking`
          : ""}{" "}
        tokens
        {m.attempts > 1 ? ` · ${m.attempts} attempts` : ""}
      </p>
    </div>
  )
}

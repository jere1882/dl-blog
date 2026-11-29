---
revised: false
tag: Large Language Models
aliases:
publish: true
slug: egyptian-ai-lens-architecture
title: "Egyptian AI Lens: Building and Evaluating an LLM Vision App with Gemini"
description: "How a frontier API model turns a requirement into a working, measured product in days: structured output, a hand-labelled evaluation set, three Gemini models compared on accuracy, latency, availability and cost, and the engineering that makes LLM calls reliable."
topic: llms
subtopics:
  - Gemini
  - structured-output
  - evaluation
  - LLM-engineering
type: project
priority: core
date: 2026-11-29
image: /sample-egyptian-images/VoK.jpg
---

> 🏺 **Try it live**: [Egyptian AI Lens](/egyptian-ai-lens) · **Code**: [github.com/jere1882/egyptianArtAnalyzer](https://github.com/jere1882/egyptianArtAnalyzer)

## Why this project

A few years ago, an app that looks at a tourist's photo of a tomb wall and tells you *which
gods are depicted, which pharaoh's cartouche is on the wall, which tomb you are standing in
and what period it dates from* would have been a research project: collect thousands of
labelled images, train a detector for each deity's iconography, a classifier for periods, an
OCR pipeline for hieroglyphs, and weeks of glue code.

With a frontier multimodal model behind an API, the same requirement becomes a few days of
work. The hard part moves: from *training models* to **specifying the task precisely,
measuring whether the model meets it, and making the calls reliable**. This post walks through
those three parts, using ancient Egyptian art as the task.

![Analysis of Akhenaten worshipping the Aten](/assets/egyptian-lens-result.jpg)
*The live demo on a holiday photo: Akhenaten and the Aten identified, each with the
iconographic evidence behind it, period and dynasty, inscription, and the call's latency and
token counts.*

## The task

Given a photo of Egyptian art (tomb painting, temple relief, statue, stela), return:

- **Figures**: who is depicted (gods, kings, queens, officials), *with the visual evidence*
  for each identification: the animal head, the crown, the cartouche.
- **Period** and finer dating (dynasty, reign).
- **Site**: the specific monument, e.g. *Tomb of Nefertari (QV66)*, when its decoration is
  distinctive, or nothing when it is not.
- **Inscription**: whether legible text is present and its gist.
- One **interesting detail** a visitor would miss.

## Structured output: a contract, not a chat

The model is not asked to "describe the image". It is given a **schema** and must return JSON
that fits it. The schema is a Pydantic model; the same object is sent to Gemini as the response
schema *and* used to validate what comes back:

```python
class Figure(BaseModel):
    evidence: str   # iconography: headdress, crown, animal head, cartouche...
    name: str       # conventional English name: "Hathor", "Ramesses II"
    kind: FigureKind  # deity | king | queen | private_person | other
    position: str   # "left", "centre", "upper right"

class ArtAnalysis(BaseModel):
    artwork_type: ArtworkType
    figures: list[Figure]
    period: Period          # enum: old_kingdom ... new_kingdom ... ptolemaic, unknown
    dating: str | None
    site: str | None        # null when the site cannot be identified
    inscription: Inscription
    interesting_detail: str

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=[image_part, prompt],
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ArtAnalysis,
    ),
)
```

<Callout icon="🧩">
**Why structured output matters.** An app cannot be built on prose. Without a schema you parse
free text with regexes and hope the model phrases things the same way every time; one
unexpected sentence breaks the UI. With structured output the model's answer is a **typed
contract**: every field is present, enums only take allowed values, and invalid responses are
caught by validation (and retried) instead of reaching the user. It also makes the output
**measurable**: `period` is an enum, so accuracy is an exact comparison. And field order is a
lever: `evidence` comes *before* `name`, so the model writes down what it sees before
committing to an identification.
</Callout>

## Architecture

```
src/egyptian_art_analyzer/   the library: schema, model catalog, prompt, image prep, Analyzer
api/index.py                 Vercel serverless entrypoint (a FastAPI app, three lines)
src/egyptian_art_lab/        dev only: vocabulary, dataset tools, evaluation harness
```

- The **library** knows nothing about the web: it can be imported from a notebook, a CLI, the
  API or the evaluation harness.
- The **API** is a thin adapter: request validation, size limits, CORS, error codes, and the
  model fallback described below. It runs as a Python function on Vercel.
- The **Gemini key lives only on the server**. The browser never sees it, and the key belongs
  to a Google project without billing, so the public demo cannot generate a bill.

## The API: FastAPI on Vercel

The model is served by a small **FastAPI** app, deployed as a Python serverless function on
Vercel at [egyptian-art-analyzer.vercel.app](https://egyptian-art-analyzer.vercel.app/docs).

| Endpoint | Purpose |
|---|---|
| `POST /api/analyze` | `{image: base64, model: tier, hint?}` → `{analysis, meta}` |
| `GET /api/models` | the model tiers the API accepts |
| `GET /api/health` | liveness check |

**Typed at both ends.** The request and response are Pydantic models, so FastAPI validates every
request before any code runs (a wrong tier or a malformed body is rejected with a `422`) and
generates the **interactive OpenAPI documentation** for free:
[`/docs`](https://egyptian-art-analyzer.vercel.app/docs). The `analysis` field is the very same
`ArtAnalysis` schema Gemini is constrained to, so the contract runs unbroken from the model to
the browser. `meta` reports which model actually answered, whether a fallback happened, the
latency and the token counts.

**Errors are part of the contract.** Failures come back with a stable `code`
(`invalid_image`, `image_too_large`, `rate_limited`, `upstream_unavailable`…) that the page maps to
a human message, instead of a stack trace.

**Only what was measured is exposed.** The `model` field accepts the three catalog tiers and
nothing else; a caller cannot point the API at an arbitrary (or more expensive) model.

### Keeping the Gemini key secret

The first version of this app shipped its API key to the browser in a `NEXT_PUBLIC_…`
environment variable, which Next.js inlines into the JavaScript bundle: anyone could read it in
the page source. Now:

- The key lives only in the API's **server-side environment variables on Vercel**; it is never
  sent to the browser, never logged, never committed.
- The browser calls the API, the API calls Gemini. The page only knows the API's public URL.
- The key belongs to a Google project **without a billing account**: even if it leaked, it could
  not run up a bill, only exhaust free-tier quota.

### CORS: who may call the API from a browser

Browsers block a page on one origin from reading responses from another unless the server allows
it. The API's CORS policy allows exactly `https://www.jeremiasrodriguez.com` (and `localhost` for
development) for `GET` and `POST`; a page hosted anywhere else that tries to call it is refused by
the visitor's own browser.

<Callout icon="⚠️" type="warning">
**CORS is not authentication.** It stops *other websites* from using the API through their
visitors' browsers, but a script calling the API directly (curl, a server) is not a browser and
ignores CORS. What actually bounds abuse here: the key has no billing account, uploads are
size-limited, only the three catalog models are reachable, and Gemini's own free-tier rate limits
apply. A public API with real costs would add per-client rate limiting and a bot check (e.g. a
CAPTCHA token verified server-side).
</Callout>

**Request size and time budgets.** Vercel caps request bodies at about 4.5 MB and function time
at 60 s, so photos are downscaled in the browser before upload, the API rejects anything larger
than its limit with `413`, and the retry deadline plus fallback keep every request inside the
60 s window.

## A hand-labelled dataset, because eyeballing is not evaluation

Trying a few photos and nodding at the answers tells you very little: the model is fluent and
confident even when it is wrong. To measure it, you need **a dataset, ground-truth labels and
metrics defined before looking at results**.

- **Images**: freely licensed photos harvested from Wikimedia Commons (every image keeps its
  source URL, author and licence), seeded from well-documented sites (the tombs of
  Tutankhamun, Seti I and Nefertari, the Mastaba of Ti, Dendera, Abu Simbel…), plus my own
  holiday photos.
- **Labels**: **I labelled every image by hand** (figures by canonical name, period, site,
  inscription present or not) and discarded the noise: exterior shots, maps, 19th-century
  engravings.
- **Tooling**: a small labelling app shows each image next to the photographer's own
  description, my labels and the model's prediction, with disagreements highlighted.

![The labelling app](/assets/egyptian-lens-labeller.jpg)
*The labeller: Horus leading Nefertari (Tomb of Nefertari, QV66). The source's own caption
helps verify the labels; one keystroke verifies or removes an image.*

Model answers are free text ("Ramses II", "King Rameses II"), so they are mapped to canonical
IDs through an **alias vocabulary** rather than judged by another LLM: scoring is deterministic,
reproducible and free.

## Models compared (as of 29 November 2026)

| Config | Model | Thinking level |
|---|---|---|
| `flash-lite` | Gemini 3.5 Flash-Lite | model default |
| `flash-low` | Gemini 3.8 Flash | LOW |
| `flash-medium` | Gemini 3.8 Flash | MEDIUM |

The same three configurations are offered in the demo's model selector: the demo exposes
exactly what was measured.

## Metrics

**Non-functional**
- **Availability**: share of requests answered correctly on the *first* attempt.
- **Eventual success**: share answered within the retry budget (up to 5 retries).
- **Latency** p50 / p90 / p95, of the successful attempt only.
- **Tokens** in / out / thinking, and **cost per 1,000 images** at list prices effective
  1 January 2027 (thinking tokens are billed as output).

**Functional**
- **Period**: accuracy *and balanced accuracy*. Most of the dataset is New Kingdom, so a model
  that always answers "New Kingdom" already scores ~80% accuracy; balanced accuracy (the mean
  of per-period recall) is the honest number.
- **Figures**: recall on every labelled image; precision and F1 only on images where the label
  lists *every* figure.
- **Site**: correct, *vague* (no site, or only "Valley of the Kings") or *confidently wrong*.
- **Inscription**: is legible text present.
- Each with a **bootstrap 95% confidence interval over images**, next to **trivial baselines**
  (always the most common period or site).

## Results

| | `flash-lite` | `flash-low` | `flash-medium` |
|---|---|---|---|
| Availability (first attempt) | 100% | TBD | TBD |
| Eventual success | 100% | TBD | TBD |
| Latency p50 / p95 | 3.6 s / 5.4 s | TBD | TBD |
| Thinking tokens per image | 0 | TBD | TBD |
| Cost per 1k images (Jan 2027) | $1.02 | TBD | TBD |
| Period accuracy | 92% [86–97] | TBD | TBD |
| Period balanced accuracy | 89% [71–96] | TBD | TBD |
| Figure recall | 67% [57–77] | TBD | TBD |
| Site: correct / vague / wrong | 41% / 12% / 47% | TBD | TBD |

*101 hand-labelled images; brackets are bootstrap 95% confidence intervals. Baselines: always
"New Kingdom" → 81% period accuracy but 17% balanced accuracy; always the most common site
(Tomb of Nefertari) → 18%. Gemini 3.8 Flash: TBD — see availability below.*

Two observations already stand out for Flash-Lite. Period is identified far above the
baseline (89% balanced accuracy vs 17%). Site is the hard field: when the model is wrong it is
usually *confidently* wrong (47%) rather than vague (12%), naming a neighbouring royal tomb with
the same decoration programme. Nefertari's tomb, visually unique, is almost always right.

**Availability is a finding in itself.** On the free tier, Gemini 3.8 Flash answered none of
the requests in the first smoke runs: dozens of attempts returned `503 — the model is
currently experiencing high demand` or `500 — deadline expired`, while Flash-Lite answered
every request on the first try in about three seconds. A model that is more accurate on paper
is worth nothing to a user if it does not answer; this is why availability is measured next
to accuracy, and why the demo falls back automatically (below).

## LLM engineering beyond the prompt

Calling an LLM from production code is a distributed-systems problem as much as a prompting one.

- **Retries with exponential backoff and full jitter.** Transient failures (503 overloaded,
  500, timeouts, and responses that fail schema validation) are retried, waiting a random time
  in `[0, min(cap, base·2ⁿ)]`. Jitter prevents many clients from retrying in lock-step.
- **A retry *budget*, not just a retry count.** On the web the request must finish within the
  host's limit (60 s on Vercel), so retries stop once a deadline is spent: a fast 503 gets
  retried, a 20-second timeout goes straight to the fallback.
- **Model fallback.** If Gemini 3.8 Flash is unavailable, the API answers with Flash-Lite and
  says so in the response; the user gets an answer instead of an error, and is told which
  model produced it.
- **Quota is not unavailability.** A `429` means *your* quota ran out, not the model; it is
  handled by waiting or switching to another project's key, and is reported separately from
  model failures.
- **Thinking level as a product knob.** More reasoning tokens can improve hard cases, but cost
  latency and money: thinking tokens are billed at the output rate. The evaluation measures
  the trade-off instead of assuming it.
- **Dynamic model selection through a catalog.** Model IDs and thinking levels live in one
  registry; the demo, the API and the evaluation all refer to *tiers*. Swapping in next
  month's model is a one-line change, re-measured by re-running the evaluation.
- **Prompt versioning.** Every prediction records the prompt version that produced it, so
  results from different prompts are never mixed.
- **Grounded abstention.** The prompt and schema allow `site: null` and "unidentified figure":
  "I can't tell" is a valid answer, and the metrics distinguish it from a confident mistake.
- **Image preprocessing.** Photos are re-oriented, converted to RGB and downscaled to 1536 px
  (in the browser before upload, and again on the server): consistent input, bounded token
  cost, and requests that fit serverless size limits.
- **Cost accounting.** Tokens are counted per attempt, including retried invalid responses
  (which are billed), so the cost per image is the real one.
- **Resumable, reproducible evaluation.** Each prediction is stored with everything that
  produced it (image hash, model, thinking level, prompt version); interrupted runs resume, and
  every number in this post can be traced back to a raw model response in the repository.
- **Security.** No key in the browser, CORS restricted to this site, and a free-tier key with
  no billing account behind the public demo.

## What changed from the first version

The first version ran on AWS Lambda from a Docker image. It worked, but idle storage of
container images kept billing a few dollars a year for an API nobody called, and the API key
shipped to the browser. The rewrite runs as a small Python function on Vercel's free tier,
keeps the key server-side, and, more importantly, comes with a dataset and an evaluation, so
model changes are decisions backed by numbers rather than impressions.

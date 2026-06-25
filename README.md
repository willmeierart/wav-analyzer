# WAV Analyzer

Upload a WAV and get a **rekordbox-style full-color waveform** plus a reliable,
in-depth analysis of the mixdown and arrangement — tuned for melodic / electro /
IDM dance music.

The guiding principle is **honesty**: every number in the report is tagged as
either **measured** (objective, standards-based DSP) or **inferred** (heuristic /
unsupervised-ML estimate), and carries a **confidence** value. Nothing is
presented as a fact unless it is one.

## What it analyzes

| Area | Highlights | Trust |
| --- | --- | --- |
| Waveform | 3-band (low/mid/high) color-coded peaks, rekordbox style | measured |
| Loudness & dynamics | Integrated/short-term/momentary LUFS, LRA, true peak (dBTP), sample peak, crest, PLR, PSR, TT-style DR, clipping detection | measured (EBU R128 / ITU-R BS.1770 via `pyloudnorm`) |
| Tonal balance | Long-term average spectrum vs a genre target curve, per-band energy, spectral tilt, centroid, rolloff, flatness, sub-30 Hz rumble | measured + inferred |
| Stereo & phase | Phase correlation, width index, per-band width, **low-end mono compatibility**, DC offset | measured |
| Musical | BPM + beat grid, key + **Camelot / Open Key** for harmonic mixing, tempo stability | measured + inferred |
| Arrangement | Laplacian spectral-clustering segmentation (McFee & Ellis), section labels (intro/build/drop/breakdown/outro) with confidence, drop & build detection, energy + novelty curves | inferred (calibrated) |
| Quality score | Transparent, auditable composite (headroom, dynamics, tonal balance, low-end control, stereo/phase, cleanliness) with the measured inputs exposed | inferred composite |

## Architecture

```
apps/web      React + TypeScript (Vite)  -- waveform renderer + report UI
apps/api      FastAPI + numpy/scipy/librosa/pyloudnorm  -- the DSP engine
packages/shared  TypeScript types mirroring the API's Pydantic schema
```

Flow: the browser uploads a file to `POST /api/analyze`; the Python engine
decodes it (`soundfile`), runs all analysis modules, and returns one
`AnalysisReport` JSON (report + 3-band waveform peaks). The frontend draws the
colored waveform and report cards. Long files can use the async job endpoints.

## Prerequisites

- Node.js >= 20 and `pnpm` (`corepack enable pnpm`)
- Python >= 3.10 and [`uv`](https://github.com/astral-sh/uv)

## Setup

```bash
# From the repo root
pnpm install                       # JS deps for web + shared
pnpm --filter @wav-analyzer/api setup   # Python venv via uv (or: cd apps/api && uv sync --extra dev)
```

## Run

One command runs the whole app (backend + frontend together):

```bash
pnpm dev    # starts the FastAPI engine (:8008) AND the Vite web app (:5178)
```

Then open http://localhost:5178. Prefer separate terminals?

```bash
pnpm api    # FastAPI on http://localhost:8008  (docs at /docs)
pnpm web    # Vite dev server on http://localhost:5178 (proxies /api -> :8008)
```

> The API defaults to port 8008. To use a different port, change `apps/api`'s
> `dev` script and set `VITE_API_TARGET` (e.g. `VITE_API_TARGET=http://localhost:9000`)
> for the web dev server.

Open the web URL, drop in a `.wav`, and explore the report.

## Plain-English summary (optional LLM)

Every report includes a human-readable `narrative`. By default it is generated
**deterministically** from the measured values (no LLM, no hallucination,
offline). To get more natural prose, add an API key:

```bash
cp apps/api/.env.example apps/api/.env   # then set OPENAI_API_KEY=...
```

The LLM is given the verified numbers + a factual draft and is instructed to
**only rephrase** them (never invent or change a value). Any failure or missing
key falls back to the deterministic summary. Works with OpenAI or any
OpenAI-compatible endpoint (OpenRouter, Anthropic, local Ollama) via
`WAV_ANALYZER_LLM_BASE_URL` / `WAV_ANALYZER_LLM_MODEL`.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check |
| `POST` | `/api/analyze` | Multipart `file` -> full `AnalysisReport` (synchronous) |
| `POST` | `/api/jobs` | Multipart `file` -> `JobState` (async, queued) |
| `GET` | `/api/jobs/{jobId}` | Poll job status / result |

## Notes on trustworthiness

- Loudness metrics follow EBU R128 / ITU-R BS.1770 via `pyloudnorm`.
- Key detection uses chroma + Krumhansl-Schmuckler templates (librosa).
- Arrangement segmentation uses peer-reviewed unsupervised MIR (Laplacian
  spectral clustering). Section *labels* are heuristic and only committed when
  feature evidence is strong; otherwise a section stays generic. All structure
  output carries calibrated confidence.
- The composite quality score is a documented weighted function of measured
  metrics; each sub-score exposes its exact inputs so it is fully auditable.

## License

[MIT](./LICENSE) © willmeierart

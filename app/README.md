# MAQAM AI Studio

A local website for the Taqāsīm research project: upload a monophonic MIDI melody,
choose Rast or Bayati, and generate continuations with the trained models.

## What works

- Landing / studio navigation, responsive layouts, keyboard access and skip link.
- Upload of one `.mid` / `.midi` file up to 5 MB, with a browser-local note preview.
- Real generation through `POST /api/continuations` (src/inference.py): the file is
  converted with the same functions that built the training data (monophonic
  reduction, frozen duration edges and pitch vocabulary, fixed tonic reference),
  continued by the LSTM or the n-gram baseline, decoded with the training-only median
  duration decoder and returned as notes, tokens and Standard MIDI Files.
- Maqam (required), tonic, model, temperature, length (16-64 events) and 1-4
  candidate "threads"; each request uses a new random seed, and the API is
  deterministic for a fixed seed.
- Piano roll with the prompt in blue and the selected continuation in copper.
- Playback and WAV export with a simple browser synth (not an oud), and
  MIDI export of prompt + continuation.
- Optional **experimental maqam tuning** (off by default): half-flat degrees get provisional
  cents offsets in playback, WAV and pitch-bend MIDI, with a 12-tone → maqam A/B button
  (`src/microtonal/`, see [../docs/MICROTONAL_INTEGRATION_REPORT.md](../docs/MICROTONAL_INTEGRATION_REPORT.md)).
- "Match my melody's pace" (on by default) rescales the continuation's decoded timing toward
  the uploaded melody's pace with a bounded factor (src/rhythm.py); the original model timing
  stays one click away and both use the same generated notes.
- After upload, `POST /api/tonic` suggests a tonic (a statistical hint, not a detector):
  - it is pre-selected only when the melody's note profile and final note agree on it and both rule out C/D;
  - a conflicting choice gets a prominent warning with a "Use X" button;
  - fourth/fifth ambiguity is always flagged;
  - a tonic picked by hand is never overwritten.
- Every lossy conversion step is returned as a warning and shown under
  "What changed when your MIDI was read".

## Model kinds in `inference_config.json`

| `kind` | Model | Notes |
|---|---|---|
| `lstm_v3` | taqasim_v3 LSTM (`src/v3/serve.py`) | **`v3_stretch_moderate_s42` = "MAQAM AI — LSTM", the default** (pace matching off by default via `rhythm_match_default`); `v3_main` hidden. Needs `data/processed/taqasim_v3/v3_vocabulary.json`, and the checkpoint must match it. |
| `motion_product` | pitch × interval n-gram (`models/motion_ngram_v1/selection/models`) | **"N-gram — Statistical baseline"**, visible |
| `lstm` | LSTM v1 / v2 (frozen taqasim_v1 vocabulary) | hidden (`"hidden": true`); v1 is the internal fallback |
| `ngram` | Order-4 Kneser-Ney baseline | hidden; one model per maqam |

Hidden models are not listed by `/api/studio/options` or `/api/studio/status` but are still served when requested by id.
`MAQAM_INFERENCE_CONFIG=inference_config.research_all_models.json` restores the previous configuration (v1 default, all visible).

## Honest limits

- Models predict 12-tone MIDI keys: half-flat maqam degrees are written as ordinary keys
  in the dataset. The optional tuning adds provisional offsets that no Arabic-music expert
  has reviewed yet.
- v1/v2 durations come from 8 duration classes (v3: 16 plus articulation); dynamics and
  ornaments are not reproduced.
- Uploads with more than 30% simultaneous notes, fewer than 8 notes or more than 20%
  out-of-range pitches are rejected with a clear message.
- Generated output was reviewed and confirmed informally by Prof. Joseph Bakarji (docs/EXPERT_FEEDBACK.md); no blinded listener or
  Arabic-music-specialist ratings yet.

API errors use `{"detail": {"code", "message"}}`: 422 for rejected files/settings
(codes such as `not_midi`, `not_monophonic`, `too_few_notes`, `pitch_range`,
`maqam_required`) and 503 when the model engine cannot start.

## Local setup (Windows PowerShell)

Requirements: Python **3.10+**, Node **20.19+ or 22.12+**, and npm. These are the
website requirements; the research environment is separate. Node 24 / Python
3.13 were used for initial verification. No external font service is contacted.

Run these commands from the **repository root** (the folder containing `src/`
and `app/`, not its parent):

```powershell
python -m venv app/backend/.venv
.\app\backend\.venv\Scripts\python.exe -m pip install -r app/backend/requirements-dev.txt
npm --prefix app/frontend ci
```

Terminal 1, from the repository root:

```powershell
.\app\backend\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2, from the repository root:

```powershell
npm --prefix app/frontend run dev
```

Open **http://127.0.0.1:5173/**, or **http://127.0.0.1:5173/#/studio**.
API documentation: **http://127.0.0.1:8000/docs**.
Stop each server with Ctrl+C.

On macOS/Linux, use `app/backend/.venv/bin/python` in place of the Windows venv
executable. The API now imports PyTorch (CPU) for inference; `app/backend/requirements.txt`
installs it. The models load on the first generation request.

Vite proxies same-origin `/api` requests to port 8000. No wildcard CORS or public
hosting is configured. The UI works without the API, with an explicit offline
status. No deployment, Git synchronization, or commit step is needed.

## Architecture

```text
app/
  backend/
    main.py            FastAPI routes and injectable application factory
    schemas.py         Pydantic response contracts
    service.py         Read-only local artifact adapter; inference boundary
    tests/test_api.py  Health, artifacts, generation, pace matching, tuning and MIDI round trips
    requirements*.txt  Isolated backend/runtime and testing dependencies
  frontend/
    src/App.tsx        Landing, studio state, API readiness and file interaction
    src/components.tsx Original woven graphics, icons and source-note piano roll
    src/midi.ts        Browser-only validation and MIDI note extraction
    src/api.ts         Typed same-origin API client
    src/audio.ts       Browser synth, playback and offline WAV rendering
    src/tuning.ts      Applies optional maqam-tuning cents to synth and piano-roll notes
    src/tonic.ts       Turns the tonic evidence into the studio's supported / uncertain / conflict message
    src/styles.css     Palette, typography, responsive layouts and focus states
    e2e/               Chrome interaction/responsiveness checks
    public/            Original favicon and bundled font licenses
```

Hash routes work on a simple static host without server rewrites. React,
TypeScript, Vite and Tailwind form the frontend. CSS design tokens and component
classes define the visual system; Tailwind is available through the Vite plugin.
`@tonejs/midi` extracts source notes for visualization only.

## API and local artifact checks

- `GET /api/health`: process health, independent of model availability.
- `GET /api/studio/status`: dataset, supported Maqams, vocabulary size, model
  file availability, capabilities and known limitations.
- `GET /api/studio/options`: served models, presets, pace-matching default and limits.
- `POST /api/tonic`: tonic evidence for an upload (supported / uncertain / conflict per tonic); no generation.
- `POST /api/continuations`: generation (see "What works"); 422 for rejected input,
  503 if the engine cannot start.

The service resolves paths from its own location, not the process working
directory. It checks these existing files without modifying them:

```text
data/processed/taqasim_v1/vocabulary.json
models/lstm_v1/best.pt
models/lstm_v1/report.json
models/ngram_v1/rast_order4.json.gz
models/ngram_v1/bayati_order4.json.gz
models/ngram_v1/metadata.json
```

Vocabulary structure and saved vocabulary SHA-256 metadata are checked; models load on
the first generation request. The API does not return local absolute paths. Ignored
artifacts may be absent on another checkout; this is reported normally.

Inference reuses `src.ngram`, `src.lstm_model`, `src.v3.serve`, the frozen preprocessing
constants and the shared decoder (`src.generation`). Never fit a vocabulary from uploaded
files or overwrite datasets, freezes or checkpoints.

## Verification commands

From the repository root:

```powershell
npm --prefix app/frontend run build
npm --prefix app/frontend test
.\app\backend\.venv\Scripts\python.exe -B -m unittest discover -s app/backend/tests -v
python -B -m unittest discover -s tests -v
```

For browser checks, start both local servers first, then:

```powershell
npm --prefix app/frontend run test:browser
```

Browser tests use an installed **Google Chrome**, headlessly, and cover real API
responses, local MIDI preview, disabled features, offline/error recovery, keyboard
navigation and no document overflow at 1440, 768, 390 and 320 pixels. Screenshots
are written under ignored `app/frontend/test-results/`. No browser is downloaded
by the application or its install script.

The production build goes to ignored `app/frontend/dist/`. Deploying it later
requires a same-origin `/api` reverse proxy to the Python backend. The project does
not provide production hosting or an authentication system.

## Font and artwork licenses

Cormorant Garamond (display), DM Sans (controls), Amiri (Arabic display), and
Markazi Text (Arabic supporting text)
are installed through Fontsource and licensed under **SIL OFL 1.1**. Their full
copyright/license notices are copied into `frontend/public/font-licenses/` and
included in the built site. System serif/sans/Arabic fallbacks remain configured.
All textile motifs and the favicon are original SVGs in this application. The
palette reference image is not copied into the website.

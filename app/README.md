# MAQAM AI Studio — Phase 1

A local website foundation for the Taqāsīm research project. The landing page and
composition studio use the copper, indigo, dusty blue, redwood, sand, and linen
palette, original woven SVG motifs, and self-hosted English/Arabic typography.

## What works

- Landing / studio navigation, responsive layouts, keyboard access and skip link.
- File selection or drag-and-drop for one `.mid` / `.midi` file up to 5 MB.
- Real browser-local note preview, file feedback, removal and error recovery.
- Format 0/1 beat-based MIDI parsing; percussion tracks are omitted. Format 2,
  SMPTE timing, empty melodies, and truncated track chunks are rejected.
- Rast/Bayati, model and temperature controls. These are local selections only.
- FastAPI health check and read-only artifact/vocabulary metadata status.
- A typed frontend client, timeout/offline states and a connection retry action.

No file is uploaded or persisted. The roll shows ordinary MIDI pitches, not
microtonal tuning. It can display polyphonic source notes; it is not an inference
tokenizer. Up to 20,000 pitched notes can be read, with the first 2,000 drawn for
preview. Changing Maqam does not transpose or reinterpret the preview.

## Intentionally unavailable

Live generation, playback, suggestion selection, MIDI export and WAV export are
disabled and labelled as in development. No sample results are fabricated.
The research functions work offline but are not connected to uploaded MIDI.
Tonic selection, microtones, polyphony reduction, out-of-vocabulary notes and
model compatibility need review before implementing that connection.

`InferenceService.generate()` raises `InferenceUnavailable`. The reserved
`POST /api/continuations` endpoint returns HTTP **503** with
`detail.code = "inference_not_enabled"`; it has no upload/request contract yet.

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
executable. Install `requirements.txt` separately only when running the existing
research pipeline; the Phase 1 API does not import PyTorch or that pipeline.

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
    tests/test_api.py  Health, missing/corrupt artifacts, metadata mismatch, 503
    requirements*.txt  Isolated backend/runtime and testing dependencies
  frontend/
    src/App.tsx        Landing, studio state, API readiness and file interaction
    src/components.tsx Original woven graphics, icons and source-note piano roll
    src/midi.ts        Browser-only validation and MIDI note extraction
    src/api.ts         Typed same-origin API client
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
  file availability, capabilities (all false in Phase 1), and known blockers.
- `POST /api/continuations`: explicit 503; never executes inference.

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

Vocabulary structure and saved vocabulary SHA-256 metadata are checked. Model
files are checked for nonempty readability, **not deserialized or validated**.
The API does not return local absolute paths. Availability never enables inference.
Ignored artifacts may be absent on another checkout; this is reported normally.

Future integration should reuse `src.ngram.load()/generate()`,
`src.lstm_model.load_checkpoint()/generate()`, frozen preprocessing constants,
and the shared playback functions. Do not duplicate models or fit new vocabulary
from uploaded files. Keep all current datasets, freezes and checkpoints intact.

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
requires a same-origin `/api` reverse proxy to the Python backend. Phase 1 does
not provide production hosting or an authentication system.

## Font and artwork licenses

Cormorant Garamond (display), DM Sans (controls), Amiri (Arabic display), and
Markazi Text (Arabic supporting text)
are installed through Fontsource and licensed under **SIL OFL 1.1**. Their full
copyright/license notices are copied into `frontend/public/font-licenses/` and
included in the built site. System serif/sans/Arabic fallbacks remain configured.
All textile motifs and the favicon are original SVGs in this application. The
palette reference image is not copied into the website.

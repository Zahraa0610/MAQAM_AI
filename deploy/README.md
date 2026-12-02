# Hosting the MAQAM AI studio on Render (public link + QR code)

One Docker service serves the website **and** the API at one URL. The public GitHub repository contains only code. The trained
models and processed data (derived from a dataset without an explicit licence) are downloaded **at container start** from a
**private** GitHub repository with a read-only token, so they are never public. Only the 139 training performances' statistics are
included; validation and test data never leave the team's machines. Uploaded MIDI files are processed in memory and not stored.

Tested locally in hosted mode (clean environment with only the image's packages): all six models generate, the website loads from
the same server, peak memory **266 MB** (fits Render's free 512 MB plan).

## 1. Build the private bundle (on the machine that has the models)

```bash
python -m src.deploy_bundle        # -> dist/maqam_deploy_artifacts.zip (~12 MB) and .zip.sha256
```

## 2. Put it in a PRIVATE GitHub repository

1. GitHub → **New repository** → name e.g. `MAQAM_AI-private-artifacts` → **Private** → Create.
2. **Add file → Upload files** → drag `dist/maqam_deploy_artifacts.zip` → Commit.
3. GitHub → Settings → Developer settings → **Fine-grained personal access tokens** → Generate new token:
   *Repository access:* only `MAQAM_AI-private-artifacts`; *Permissions → Contents:* **Read-only**; expiry 90 days. Copy the token.

## 3. Create the Render service

1. Sign in at <https://render.com> (GitHub login is easiest) → **New + → Web Service** → **Public Git Repository** →
   `https://github.com/Zahraa0610/MAQAM_AI` → Continue. (Or **New + → Blueprint** if the repository is connected; it reads `render.yaml`.)
2. Name `maqam-ai` (this becomes `https://maqam-ai.onrender.com` if free), Language/Runtime **Docker**, Branch `main`,
   Instance type **Free**.
3. **Environment variables:**
   | Key | Value |
   |---|---|
   | `ARTIFACTS_REPO` | `<your-github-username>/MAQAM_AI-private-artifacts` |
   | `ARTIFACTS_TOKEN` | the token from step 2 (keep it secret) |
   | `ARTIFACTS_SHA256` | contents of `dist/maqam_deploy_artifacts.zip.sha256` (optional integrity check) |
4. Advanced → **Health Check Path** `/api/health` → **Create Web Service**. The first build takes about 5–10 minutes.
5. Open `https://<your-service>.onrender.com/#/studio`. The status line should show the models as available.

## 4. Good to know

- **Free plan sleeps** after ~15 minutes without visitors; the next visit waits ~1 minute while it wakes and re-downloads the bundle.
  Open the link a few minutes before the presentation. A paid instance removes the sleep.
- **Updating the models:** rebuild the bundle, upload it again to the private repository (same file name), update `ARTIFACTS_SHA256`,
  then **Manual Deploy → Restart** on Render. Code changes on `main` redeploy automatically.
- **If the token expires,** generation stops with "Generation unavailable" (the site still loads); create a new token and update the variable.
- **Licence:** the dataset author approved our use of the data for this project (email, 28 October 2026), but the dataset has no
  explicit licence and redistribution was not discussed, so models and data stay in the private artifact repository. The footer labels
  the site as an academic demo with the dataset credit. Take the service down if the dataset author asks (Render → Settings → Suspend).

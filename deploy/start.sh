#!/bin/sh
# Container start: fetch the PRIVATE model bundle (never baked into the public image), verify it, then serve.
set -eu
if [ ! -f models/lstm_v1/best.pt ]; then
  : "${ARTIFACTS_REPO:?set ARTIFACTS_REPO (owner/private-repo) in the Render environment}"
  : "${ARTIFACTS_TOKEN:?set ARTIFACTS_TOKEN (read-only GitHub token) in the Render environment}"
  FILE="${ARTIFACTS_FILE:-maqam_deploy_artifacts.zip}"
  echo "Fetching private artifacts $FILE from $ARTIFACTS_REPO"
  curl -fsSL -H "Authorization: Bearer $ARTIFACTS_TOKEN" -H "Accept: application/vnd.github.raw" \
       "https://api.github.com/repos/$ARTIFACTS_REPO/contents/$FILE" -o /tmp/artifacts.zip
  if [ -n "${ARTIFACTS_SHA256:-}" ]; then
    echo "$ARTIFACTS_SHA256  /tmp/artifacts.zip" | sha256sum -c -
  fi
  python -c "import zipfile; zipfile.ZipFile('/tmp/artifacts.zip').extractall('.')"
  rm /tmp/artifacts.zip
fi
exec python -m uvicorn app.backend.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1

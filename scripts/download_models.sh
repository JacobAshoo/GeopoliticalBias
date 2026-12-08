#!/usr/bin/env bash
# Downloads the four study models at their pinned revisions.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
python - <<'PY'
import json
from huggingface_hub import snapshot_download
revs = json.load(open("data/model_revisions.json"))
for repo, sha in revs.items():
    print("downloading", repo, sha, flush=True)
    path = snapshot_download(repo, revision=sha, allow_patterns=[
        "*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "merges.txt"])
    print("done", repo, path, flush=True)
PY

#!/usr/bin/env bash
# One-command deploy to a Hugging Face Space (Docker SDK, port 7860).
#   scripts/deploy_hf_space.sh <hf-username>/<space-name> [--public]
# Publishes the *committed* HEAD of this repo (git archive) with the Space front-matter prepended to README.md.
# Nothing happens until you type the confirmation word. Needs: git, and `hf auth login` (or HF_TOKEN) with a write token.
# The Space is created PRIVATE unless --public is passed. The ANTHROPIC_API_KEY is NOT uploaded by this script:
# leave it unset (LLM fallback stays off) or add it yourself in Space Settings -> Variables and secrets.
set -euo pipefail
SPACE="${1:-}"; VIS="--private"; [[ "${2:-}" == "--public" ]] && VIS=""
[[ "$SPACE" == */* ]] || { echo "usage: $0 <hf-username>/<space-name> [--public]"; exit 2; }
cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain)" ]] || { echo "Working tree has uncommitted changes; commit first (only HEAD is deployed)."; exit 1; }
HF=$(command -v hf || command -v huggingface-cli || true)
[[ -n "$HF" ]] || { echo "Install the HF CLI: pip install -U huggingface_hub"; exit 1; }

echo "About to publish commit $(git rev-parse --short HEAD) to https://huggingface.co/spaces/$SPACE"
echo "Visibility: ${VIS:+private}${VIS:-PUBLIC}. LLM fallback: off unless you add ANTHROPIC_API_KEY as a Space secret."
read -r -p "Type 'deploy' to continue: " ok; [[ "$ok" == "deploy" ]] || { echo "Aborted."; exit 1; }

STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
git archive HEAD | tar -x -C "$STAGE"
{ cat deploy/hf_space_frontmatter.yml; echo; cat README.md; } > "$STAGE/README.md"
"$HF" repo create "$SPACE" --repo-type space --space-sdk docker $VIS --exist-ok
"$HF" upload "$SPACE" "$STAGE" . --repo-type space --commit-message "Deploy jobex $(git rev-parse --short HEAD)"
echo "Done: https://huggingface.co/spaces/$SPACE  (first build takes a few minutes)"

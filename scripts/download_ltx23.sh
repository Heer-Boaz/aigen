#!/usr/bin/env bash
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

manifest="$repo_root/model_sources/ltx23_nvfp4.json"
source_root="$ltx23_root/Wan2GP"
runtime_python="$ltx23_root/venv/bin/python"
require_file "$venv_python"
require_file "$manifest"
args=()
if [[ "${AIGEN_MODEL_DOWNLOAD_DRY_RUN:-0}" == 1 ]]; then
  args+=(--dry-run)
else
  require_file "$runtime_python"
  require_file "$source_root/shared/api.py"
fi

run "$venv_python" -m aigen.cli models download --manifest "$manifest" \
  --models-root "$source_root" "${args[@]}"
if [[ "${AIGEN_MODEL_DOWNLOAD_DRY_RUN:-0}" == 1 ]]; then
  exit 0
fi

# Let the pinned WanGP release create its own first-run configuration without a UI.
run env PYTHONPATH="$source_root" HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False \
  "$runtime_python" - "$ltx23_root" <<'PY'
from pathlib import Path
import sys

from shared.api import init

root = Path(sys.argv[1]).resolve()
config = root / "config/wgp_config.json"
config.parent.mkdir(exist_ok=True)
session = init(root=root / "Wan2GP", config_path=config, output_dir=root / "outputs", console_output=False)
try:
    session.get_default_settings("ltx2_22B_nvfp4")
finally:
    session.close()
PY

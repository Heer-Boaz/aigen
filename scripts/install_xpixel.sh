#!/usr/bin/env bash
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

revision="2f388de1460b0732506f4d4764691008ec3b8a20"
source_root="$repo_root/runtime/xpixel-flux2"
require_file "$venv_python"
if [[ ! -d "$source_root/.git" ]]; then
  run git clone --no-checkout --depth 1 https://github.com/rhinoc/xpixel-flux2.git "$source_root"
fi
if ! git -C "$source_root" cat-file -e "$revision^{commit}" 2>/dev/null; then
  run git -C "$source_root" fetch --depth 1 origin "$revision"
fi

# Build from the pinned tree without changing the checkout. The adapter passes the local
# backbone path and leaves process-wide logging and precision settings to the host.
build="$(mktemp -d)"
trap 'rm -rf -- "$build"' EXIT
git -C "$source_root" archive "$revision" pyproject.toml README.md LICENSE src | tar -xf - -C "$build"
run git -C "$build" apply --unidiff-zero "$script_dir/patches/xpixel-local-backbone.patch"
run "$venv_python" -m pip install --no-deps --no-build-isolation "$build"
run "$venv_python" -m aigen.cli models download \
  --manifest "$repo_root/model_sources/xpixel_flux2.json" --models-root "$repo_root/aigen/models"

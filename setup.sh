#!/bin/bash
# Installs the Python packages, the SHARP code and Apple's model. Can be run again at any time.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

sharp_repo=https://github.com/apple-aiml-research/ml-sharp
sharp_commit=aed6527499ef91cba3b54c18d49a870f25947190
model="$HOME/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt" # where SHARP itself looks, too
model_url=https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
model_bytes=2809738232
model_sha256=94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d

fail() {
  echo "Error: $1" >&2
  exit 1
}

[ "$(uname -s)" = Darwin ] || fail "this only runs on macOS."
[ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ] || fail "a Mac with Apple silicon is required."
macos="$(sw_vers -productVersion)"
[ "${macos%%.*}" -ge 27 ] || fail "macOS 27 or later is required. This Mac runs macOS $macos."
xcode-select -p >/dev/null 2>&1 || fail "the Command Line Tools are missing. Install them with: xcode-select --install"
sdk="$(xcrun --sdk macosx --show-sdk-version 2>/dev/null || true)"
[ "${sdk%%.*}" -ge 27 ] 2>/dev/null || fail "the Command Line Tools are too old (SDK ${sdk:-unknown}, needs 27). Update them in System Settings > General > Software Update."

needed=3 # GB
[ -f "$model" ] || needed=6
free=$(($(df -Pk "$HOME" | awk 'NR == 2 { print $4 }') / 1048576))
[ "$free" -ge "$needed" ] || fail "not enough free disk space: $free GB free, about $needed GB needed."
memory=$(($(sysctl -n hw.memsize) / 1073741824))
[ "$memory" -ge 16 ] || echo "Warning: this Mac has $memory GB of memory. 10 to 12 GB are used, so it may be very slow or fail."

if [ ! -f "$model" ]; then
  cat <<TEXT
The SHARP model will be downloaded from Apple (2.8 GB). Apple licenses it for non-commercial
scientific research only. Please read the license:
$sharp_repo/blob/$sharp_commit/LICENSE_MODEL

TEXT
  if [ "${1:-}" != --accept-model-license ]; then
    [ -t 0 ] || fail "to accept the license without a prompt, run: ./setup.sh --accept-model-license"
    read -r -p 'Type "yes" to accept the license and continue: ' answer || true
    case "$answer" in [yY] | [yY][eE][sS]) ;; *) answer=no ;; esac
    [ "$answer" != no ] || fail "the license was not accepted. Nothing was installed."
  fi
fi

offline="the packages could not be downloaded. Check your internet connection and run ./setup.sh again."
uv="$(command -v uv || true)"
if [ -z "$uv" ]; then
  # Install uv into this folder, using the Python of the Command Line Tools.
  if [ ! -x build/uv/bin/uv ]; then
    python3 -m venv build/uv
    build/uv/bin/python -m pip install -qqq --retries 1 --disable-pip-version-check uv || fail "$offline"
  fi
  uv=build/uv/bin/uv
  export UV_NO_CACHE=1
fi
echo "Installing Python packages ..."
[ -x .venv/bin/python ] || "$uv" venv --quiet --clear --python 3.13 .venv || fail "$offline"
export VIRTUAL_ENV="$PWD/.venv"
"$uv" pip install --quiet -r requirements.txt || fail "$offline"
# --no-deps: SHARP also lists gsplat, which needs an Nvidia GPU and is not used here.
"$uv" pip install --quiet --no-deps "sharp @ git+$sharp_repo@$sharp_commit" || fail "$offline"

if [ ! -f "$model" ]; then
  echo "Downloading the SHARP model ..."
  mkdir -p "$(dirname "$model")"
  if [ "$(stat -f %z "$model.part" 2>/dev/null || echo 0)" != "$model_bytes" ]; then
    curl --fail --location --continue-at - --output "$model.part" "$model_url" \
      || fail "the download failed. Run ./setup.sh again to continue it."
  fi
  echo "Checking the download ..."
  if [ "$(shasum -a 256 "$model.part" | cut -d ' ' -f 1)" != "$model_sha256" ]; then
    rm "$model.part"
    fail "the downloaded model is damaged. Please run ./setup.sh again."
  fi
  mv "$model.part" "$model"
fi

./spatial --help >/dev/null # builds the renderer
echo "Done. Try it with: ./spatial docs/photo.jpg"

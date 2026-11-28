#!/usr/bin/env bash
# ODROID-M1S 8 GB (RK3566, Ubuntu 22.04+): build llama.cpp (CPU), fetch the model, install isa_core.
# Usage: bash setup-m1s.sh /path/to/isa
set -euo pipefail
ISA_DIR="${1:?usage: setup-m1s.sh /path/to/isa}"
MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf"

sudo apt-get update
sudo apt-get install -y git cmake build-essential python3-venv curl

if [ ! -d "$HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
fi
cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$HOME/llama.cpp/build" --target llama-server -j "$(nproc)"

mkdir -p "$HOME/models"
[ -f "$HOME/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf" ] || \
  curl -L -o "$HOME/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf" "$MODEL_URL"

python3 -m venv "$HOME/isa-venv"
"$HOME/isa-venv/bin/pip" install -e "$ISA_DIR[web]"
echo
echo "Next: edit and install isa-llama-server.service (see header), then:"
echo "  $HOME/isa-venv/bin/python -m isa_core --platform odroid-m1s health"

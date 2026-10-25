#!/bin/bash
# Concurrency sweep against a running server: one JSON per (arm tag, c, ISL, OSL).
#
# usage: TOKENIZER=<model path> bench_client.sh <tag>
#   env: PORT=25000  OUT=/tmp/mono-bench  SPECS="8192 1024[,1024 1024]"  CONCS="1 4 8 16"
#
# num_prompts = 10 x concurrency, random prompts of exact length (range ratio 1),
# 2 warmup requests, seed 1, so every arm sees the same requests. A result file
# that already exists is moved aside: bench_serving appends to it.
set -euo pipefail
tag="${1:?tag, e.g. standard, arf or mono}"
: "${TOKENIZER:?set TOKENIZER to the model path}"
port="${PORT:-25000}"
out="${OUT:-/tmp/mono-bench}"
mkdir -p "$out"
cd /tmp
IFS=, read -ra specs <<< "${SPECS:-8192 1024}"
for spec in "${specs[@]}"; do
  read -r il ol <<< "$spec"
  for c in ${CONCS:-1 4 8 16}; do
    n=$((c * 10))
    file="${out}/${tag}_c${c}_i${il}_o${ol}.json"
    if [ -e "$file" ]; then
      mv "$file" "${file}.$(date +%s)"
    fi
    echo "BEGIN ${tag} il=${il} ol=${ol} c=${c} n=${n}"
    python3 -m sglang.bench_serving \
      --backend sglang \
      --host 127.0.0.1 \
      --port "$port" \
      --dataset-name random \
      --random-input-len "$il" \
      --random-output-len "$ol" \
      --random-range-ratio 1 \
      --num-prompts "$n" \
      --max-concurrency "$c" \
      --warmup-requests 2 \
      --seed 1 \
      --tokenizer "$TOKENIZER" \
      --output-file "$file"
    echo "END ${tag} il=${il} ol=${ol} c=${c}"
  done
done
echo "CLIENT DONE ${tag}"

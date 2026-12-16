#!/usr/bin/env bash
# Chạy lại toàn bộ notebook theo thứ tự rồi dọn metadata.
# Trên CPU 4 nhân mất khoảng 1 giờ (phần lớn là notebook 03–05); có GPU sẽ nhanh hơn nhiều.
#
#   bash scripts/run_all.sh            # chạy tất cả
#   bash scripts/run_all.sh 01 06      # chỉ chạy notebook 01 và 06
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/notebooks"

if [ "$#" -gt 0 ]; then
  NOTEBOOKS=()
  for prefix in "$@"; do NOTEBOOKS+=("$prefix"_*.ipynb); done
else
  NOTEBOOKS=(0*.ipynb)
fi

for nb in "${NOTEBOOKS[@]}"; do
  echo "=== $(date +%H:%M:%S) $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
python "$ROOT/scripts/clean_notebooks.py" "${NOTEBOOKS[@]}"

#!/bin/bash
# Kaggle kernel'ının canlı logunu akıtır. Oturum biter/kopar/yeni versiyon gelirse yeniden bağlanır, hiç kapanmaz.
K=${1:-<kaggle-user>/yolo26n-v4mix}
NOISE='Debugger warning|frozen modules|PYDEVD|Debugging will proceed|MissingIDFieldWarning|_validate\(nbdict|get_trial_id|warnings.warn|^\s*$'
while true; do
  echo; echo "=== $K  $(kaggle kernels status $K 2>&1 | sed 's/.*has status //')  $(date '+%H:%M:%S')"
  kaggle kernels logs -f "$K" 2>&1 | stdbuf -o0 tr '\r' '\n' | grep --line-buffered -vE "$NOISE"
  echo "=== akış kapandı: $(kaggle kernels status $K 2>&1 | sed 's/.*has status //')  $(date '+%H:%M:%S') — 30 sn sonra yeniden bağlanıyor"
  sleep 30
done

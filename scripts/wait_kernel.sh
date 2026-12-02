#!/bin/bash
# usage: scripts/wait_kernel.sh <slug>  — polls every 60 s until the kernel finishes, then prints its status
for i in $(seq 1 600); do
  s=$(.venv/Scripts/kaggle.exe kernels status "aasthachauhan8979/$1" 2>&1)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*|*rror*) echo "$s"; exit 0;; esac
  sleep 60
done
echo "timeout: $s"

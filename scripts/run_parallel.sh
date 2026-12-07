#!/bin/bash
# 명령 목록 파일의 각 줄을 N개씩 동시에 실행한다.  사용법: bash scripts/run_parallel.sh cmds/stage1_A.txt 2
mkdir -p logs
grep -v '^\s*#' "$1" | grep -v '^\s*$' | xargs -d '\n' -P "${2:-2}" -I{} bash -c '{}'
echo "[all done] $1"

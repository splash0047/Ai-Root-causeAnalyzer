#!/usr/bin/env bash
# Invoked from the default branch. Never run scripts from the candidate on the host.
set -euo pipefail
src=$(realpath "${1:?supply an exported candidate directory}")
test -d "$src"
test ! -e "$src/.git"
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --pids-limit 64 --memory 384m --cpus 1 --user 65534:65534 \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=16m \
  --mount "type=bind,source=$src,target=/candidate,readonly" -w /candidate \
  node:22-alpine sh -ec 'set -- repair-tests/*.test.mjs; test -f "$1"; timeout 60 node --test "$@"'

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -d "$ROOT/.git" ]]; then
  echo "FAIL: .git metadata is present" >&2
  exit 1
fi

PATTERN='mail\.ustc|@ustc|qq\.com|latex\.ustc|/root/[^/]+|/home/[^/]+|/Users/[^/]+'
if rg -n -i --hidden --glob '!**/verl/**' --glob '!**/scripts/check_anonymity.sh' "$PATTERN" "$ROOT"; then
  echo "FAIL: possible author or machine identifier found" >&2
  exit 1
fi

if find "$ROOT" -type d -name .git -print -quit | grep -q .; then
  echo "FAIL: nested .git metadata is present" >&2
  exit 1
fi

echo "Anonymous-package scan passed."

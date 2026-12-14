#!/bin/bash
# ~/llm/hermes/bench/run.sh --brain fast|research [--only id,id]   -> results-<brain>.jsonl + console table
exec python3 -I "$(dirname "$0")/run.py" "$@"

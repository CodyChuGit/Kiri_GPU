#!/bin/bash
# e2e.sh: waits until no foreign GPU hold blocks hermes, then runs the phase-1 end-to-end tests through Hermes.
# Log: ~/llm/hermes/e2e.log. Never evicts anything: it only waits.
LOG=~/llm/hermes/e2e.log; K=~/llm/container/ks
export DOCKER_HOST=unix:///run/kiri/docker.sock
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $LOG; }
while :; do
  b=$($K status | python3 -c 'import sys,json;s=json.load(sys.stdin);print(",".join(sorted({h["by"] for h in s["holds"] if "hermes" not in h["by"]})))')
  [ -z "$b" ] && break; say "waiting: GPUs held by $b"; sleep 120
done
say "GPUs free of foreign holds; test 1: fox image + spoken caption"
t0=$(date +%s)
docker exec rt-hermes hermes -z "Make an image of a red fox in snow, then read me a one-line caption out loud. Reply with the two file paths." 2>&1 | tee -a $LOG
say "test 1 took $(( $(date +%s)-t0 )) s; newest jobs:"; ls -dt /box/exchange/hermes/jobs/* | head -4 | while read d; do ls $d; done | tee -a $LOG
if [ "${RESEARCH:-1}" = 1 ]; then
  KIRI_SCHED_BY=hermes-tools $K release >/dev/null 2>&1; say "released hermes-tools holds (ComfyUI)"; sleep 20
  say "test 2: box/research escalation (DeepSeek, both cards)"
  t0=$(date +%s)
  curl -s -m 1800 127.0.0.1:8400/v1/chat/completions -H content-type:application/json \
    -d '{"model":"box/research","messages":[{"role":"user","content":"In two sentences: why does a 2-card model need both RTX 3090s?"}],"max_tokens":200}' \
    | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("model"),"|",(d.get("choices") or [{}])[0].get("message",{}).get("content") or d)' | tee -a $LOG
  say "test 2 took $(( $(date +%s)-t0 )) s"
fi
say done

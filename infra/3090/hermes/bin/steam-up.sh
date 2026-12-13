#!/bin/bash
# steam-up.sh: start GLM-Steam S24 (Maya, one card) as a child of the kiri-sched one-card runtime $RT
# that hermes-gate just took (box/character). hermes-gate sets CARD (card index), RT, PORT.
# Same engine/command as ROUTING.md's run-maya-steam-s24.sh, but on port $PORT (8085: 8080 is DeepSeek's).
set -eu
: "${CARD:?}" "${RT:?}" "${PORT:=8085}"
export DOCKER_HOST=${DOCKER_HOST:-unix:///run/kiri/docker.sock}
M=/home/rtx3090/llm/engines/project-maya
docker rm -f rt-hermes-steam >/dev/null 2>&1 || true
docker run -d --name rt-hermes-steam --network host --ipc host --gpus "device=$CARD" \
  --label dev.kiri.sched.runtime="$RT" --label dev.kiri.sched.parent="$RT" \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  -e HOME=/home/rtx3090 -e PYTHONUNBUFFERED=1 \
  -v /home/rtx3090/llm:/home/rtx3090/llm -v /models:/models -v /cache:/cache \
  -v /usr/local/cuda-13.1:/usr/local/cuda-13.1:ro -w "$M" box-runtime:1 \
  "$M/.venv/bin/python" "$M/maya.py" --config "$M/maya-steam-s24.json" --port "$PORT" >/dev/null
echo "rt-hermes-steam starting on card $CARD :$PORT (child of $RT)"

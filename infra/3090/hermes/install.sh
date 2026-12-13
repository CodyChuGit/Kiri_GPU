#!/usr/bin/env bash
# Build hermes-runtime:1, lay out /box/runtimes/hermes, seed the Hermes home, (re)create the Kiri stack.
# Re-runnable: never overwrites an existing state/config.yaml, .env, SOUL.md or skills (edit them in place).
#   VOICE_SRC=~/voice-core-bench bash infra/3090/hermes/install.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VOICE_SRC=${VOICE_SRC:-/home/rtx3090/voice-core-bench}
RT=/box/runtimes/hermes
export DOCKER_HOST=${DOCKER_HOST:-unix:///run/kiri/docker.sock}
mkdir -p $RT/{state,config,build} /box/exchange/hermes/jobs /box/config/kiri/stacks/hermes

# 1. build context (throttled copy; build dirs and .git left out)
CTX=$RT/build/ctx
mkdir -p $CTX
ionice -c3 nice -n19 rsync -a --delete --exclude target $HERE/ $CTX/hermes/
ionice -c3 nice -n19 rsync -a --delete --exclude .git --exclude 'build*' $VOICE_SRC/Breeze-TTS-2.cpp/ $CTX/breeze/
ionice -c3 nice -n19 rsync -a --delete --exclude .git --exclude 'build*' --exclude samples --exclude reports \
  $VOICE_SRC/x2streaming.cpp/third_party/transcribe.cpp/ $CTX/transcribe/
nice -n10 docker build --network host -t hermes-runtime:1 -f $CTX/hermes/image/Dockerfile $CTX

# 2. config and seeds
install -m 644 $HERE/config/gate.toml $RT/config/gate.toml
S=$RT/state
mkdir -p $S/seed $S/skills $S/work $S/home
install -m 644 $HERE/config/AGENTS.md $S/seed/AGENTS.md
[ -f $S/SOUL.md ] || install -m 644 $HERE/config/SOUL.md $S/SOUL.md
[ -f $S/work/AGENTS.md ] || install -m 644 $HERE/config/AGENTS.md $S/work/AGENTS.md
mkdir -p $S/skills/box && [ -d $S/skills/box/box-rules ] || cp -r $HERE/config/skills/box/box-rules $S/skills/box/
if [ ! -f $S/config.yaml ]; then
  PW=$(head -c 18 /dev/urandom | base64 | tr -d '/+=')
  sed "s/__WEBAPP_PASSWORD__/$PW/" $HERE/config/config.yaml > $S/config.yaml
  chmod 600 $S/config.yaml
  umask 077; printf 'user: cody\npassword: %s\n' "$PW" > $RT/webapp-login.txt
fi
if [ ! -f $S/.env ]; then
  umask 077
  printf 'API_SERVER_KEY=%s\nAPI_SERVER_HOST=127.0.0.1\nAPI_SERVER_PORT=8642\nAPI_SERVER_MODEL_NAME=hermes\n' \
    "$(head -c 32 /dev/urandom | xxd -p -c 64)" > $S/.env
fi

# 3. stack
install -m 644 $HERE/stack/compose.yaml /box/config/kiri/stacks/hermes/compose.yaml
cd /box/config/kiri/stacks/hermes && docker compose up -d --force-recreate
echo "rt-hermes up. Webapp login: $RT/webapp-login.txt; API key: $S/.env"

# rt-hermes: Hermes Agent as the box's orchestrator (phase 1)

[Hermes Agent](https://github.com/NousResearch/hermes-agent) (Nous Research, MIT), pinned to **v1.0.3**
(official image `nousresearch/hermes-agent:v1.0.3@sha256:a573bcc2…`), runs in the Kiri container
`rt-hermes` and tool-calls the rest of the box. CPU only; GPU work goes through kiri-sched.

```
 Cody ── Tailscale ── tailscale serve ──┬─ :9120 webapp ─┐
                                        └─ :8642 API ────┤  rt-hermes (host network, 127.0.0.1 only)
                                                         ▼
                                   Hermes gateway (agent loop, cron, sessions, skills)
                                       │ model = box/fast | box/research | box/character
                                       ▼
            hermes-gate :8400 (Rust) ── kiri-sched admin socket (use/hold --by hermes, never --force)
                 ├─ box/fast      Inkling 2 Mini, maya-ik2 :8180   (runtime inkling, 1 card, default brain)
                 ├─ box/research  DeepSeek V4.1 Flash, Maya :8080  (runtime maya-deepseek, 2 cards)
                 └─ box/character GLM-Steam S24, Maya :8085        (card-test-a lease + child container)
                                       │ MCP
            box-mcp :8410 (Rust) ── gpu / jobs / image / voice / files / ops tools
            research-mcp :8790, Playwright MCP :8931 (stack research)
```

## Ports (all 127.0.0.1)

| port | what |
|---|---|
| 8400 | hermes-gate, OpenAI-compatible: `/v1/chat/completions`, `/v1/models`, `/status`, `/health` |
| 8410 | box-mcp, MCP streamable HTTP at `/mcp` (`/healthz`) |
| 8642 | Hermes API server (OpenAI-compatible agent: `/v1/chat/completions`, `/v1/responses`, `/v1/runs`), bearer = `API_SERVER_KEY` in `state/.env` |
| 9120 | Hermes webapp (sign-in: `/box/runtimes/hermes/webapp-login.txt`) |

## Brains: Inkling *and* DeepSeek

- **box/fast** (default) = Inkling 2 Mini on one card. If it is down, the gate asks kiri-sched for
  `inkling` (`use inkling 30 --by hermes`), waits until it answers, and renews the hold while in use.
- **box/research** = DeepSeek V4.1 Flash on both cards, used through **subagents** (`delegation.model`)
  or `/model research`. The gate only starts it when both cards are free or held by hermes itself;
  otherwise it answers **503 `gpu_busy`** naming who holds the cards (nothing is evicted). While hermes
  holds DeepSeek, box/fast requests are served by DeepSeek too (no ping-pong); 5 minutes after the last
  research request the gate gives the cards back to Inkling. The home runtime (DeepSeek), when idle and
  unheld, gives way to Inkling and to ComfyUI jobs.
- **box/character** = GLM-Steam S24 on one card (`steam-up.sh` starts it as a child of `card-test-a`).
- Role map: `/box/runtimes/hermes/config/gate.toml`. To add Qwen 4 later as `box/fast-alt`: a `[[role]]`
  with `runtime = "qwen4"`, `upstream = "http://127.0.0.1:8182/v1"`, `model = "qwen4-35b-a3b"`, list it
  under `providers.box.models` in `state/config.yaml`, then `docker restart rt-hermes`.

## box-mcp tools

| set | tools | backend |
|---|---|---|
| gpu | `box_status`, `gpu_lease`, `gpu_release`, `runtime_use`, `runtime_stop` | kiri-sched admin socket, `--by hermes-tools`, never `--force` |
| jobs | `job_status`, `job_wait`, `job_cancel`, `job_list` | outputs in `/box/exchange/hermes/jobs/<id>/` (+ `job.json`) |
| image | `image_generate` | ComfyUI one-card runtime (comfyui-1a/1b), Krea 2 turbo int8, 8 steps, 1480x992 |
| voice | `speak`, `transcribe` | Breeze-TTS-2 q4_k and Qwen3-ASR-1.7B q8_0, **CPU builds inside the image** (no GPU lease); set `BREEZE_URL` to use a GPU breeze-server |
| files | `exchange_ls`, `exchange_read`, `exchange_write` | only under `/box/exchange` |
| ops | `logs`, `disk`, `temps`, `runtime_health` | journal (ro), docker logs, `/sys/class/hwmon` |

GPU holds use two owner names: `hermes` (the gate's brain holds) and `hermes-tools` (box-mcp), because
kiri-sched replaces a named caller's earlier hold with its new one, and the brain and an image job must
be able to hold different cards at the same time.

## Talk to it

- Browser: `https://3090-server.tail15af48.ts.net:9120` (Tailscale only), user/password in
  `/box/runtimes/hermes/webapp-login.txt`.
- CLI in the container: `docker exec -it rt-hermes hermes` (chat), one shot:
  `docker exec rt-hermes hermes -z "what is on the GPUs?"`, switch brain in chat: `/model research`.
- API: `curl -H "Authorization: Bearer $KEY" http://127.0.0.1:8642/v1/chat/completions -d '{"model":"hermes","messages":[...]}'`
  (`KEY` from `/box/runtimes/hermes/state/.env`; on the tailnet `https://3090-server.tail15af48.ts.net:8642`).
- Raw brains (no agent): `http://127.0.0.1:8400/v1`, model `box/fast` | `box/research` | `box/character`.

## Files

| path | what |
|---|---|
| `/box/config/kiri/stacks/hermes/compose.yaml` | the stack (`restart: always`, 8 GB cap, no GPU) |
| `/box/runtimes/hermes/state/` | HERMES_HOME: `config.yaml`, `.env`, `SOUL.md`, `skills/box/box-rules/`, sessions, memories, `work/AGENTS.md` |
| `/box/runtimes/hermes/config/gate.toml` | role map |
| `/box/exchange/hermes/jobs/` | tool outputs |

## Install / update

```
bash infra/3090/hermes/install.sh      # builds hermes-runtime:1, seeds state (never overwrites it), recreates rt-hermes
```

## Undo

```
cd /box/config/kiri/stacks/hermes && DOCKER_HOST=unix:///run/kiri/docker.sock docker compose down
DOCKER_HOST=unix:///run/kiri/docker.sock docker rm -f rt-hermes-steam   # if box/character was used
kiri-sched release --by hermes; kiri-sched release --by hermes-tools
tailscale serve --https=9120 off; tailscale serve --https=8642 off
sudo systemctl disable kiri-stack@hermes     # if it was enabled
# optional, deletes Hermes' memory/sessions: mv /box/runtimes/hermes /box/runtimes/hermes.removed-$(date +%F)
```

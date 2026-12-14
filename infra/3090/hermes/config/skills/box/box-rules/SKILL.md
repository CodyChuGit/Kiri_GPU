---
name: box-rules
description: House rules for GPU work, big files and long jobs on 3090-server. Read before leasing GPUs, starting runtimes, downloading or copying large files, or scheduling long jobs.
version: 1.0.0
---

# Box rules (3090-server)

1. **One big model at a time.** DeepSeek, GLM, Qwen 3.8 and most video/3D runtimes take both cards.
   One-card runtimes (inkling, qwen4, comfyui-1a/1b, acexl, qwen3-tts, card-test-a/b) can share the box.
2. **Ask kiri-sched, as hermes.** Use the box MCP tools (`box_status`, `runtime_use`, `gpu_lease`,
   `gpu_release`): they always pass `--by hermes-tools` and never `--force`. Your brain's holds are
   `hermes` (hermes-gate). Never run a GPU container yourself outside kiri-sched.
3. **Never evict.** If `box_status` shows someone else's hold (e.g. `admin-socket:ernie-bench`) or a
   runtime with requests in flight, do not switch. Report who holds the cards and until when
   (`until` is epoch ms), then retry later or queue the work.
4. **Release what you take.** After a GPU job, `gpu_release` / `runtime_stop` so the cards go home.
5. **Throttle big I/O.** Downloads or copies over ~1 GB: `ionice -c3 nice -n19 ...`, resumable
   (`curl -C -`, `rsync --partial`), and never fill `/` (check `disk` first).
6. **Night window 1-7 AM ET** for long batch jobs (benchmarks, big renders, bulk transcodes). In the
   day, keep GPU jobs short unless Cody asks.
7. **Slow tools return jobs.** `image_generate`, `speak`, `transcribe` return a job id; outputs land in
   `/box/exchange/hermes/jobs/<id>/`. Use `job_wait` instead of polling in a loop.
8. **Escalation.** Hard multi-step plans or long research with a cited write-up -> delegate to a
   subagent (it runs on box/research = DeepSeek, both cards). If the gate answers `gpu_busy`, keep going
   on box/fast or tell Cody when to retry.

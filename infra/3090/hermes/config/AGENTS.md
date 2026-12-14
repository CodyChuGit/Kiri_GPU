# Working on 3090-server

- Box map: `/routing/ROUTING.md` (read-only copy of ~/llm/ROUTING.md) says which local model does what and
  how kiri-sched decides who holds the GPUs.
- Shared files: `/box/exchange` (research reports in research/<project>/, ComfyUI output in comfyui/out/,
  your job outputs in hermes/jobs/<id>/). Put anything you make for Cody under /box/exchange/hermes/.
- GPU runtimes (kiri-sched names): inkling, maya-deepseek, maya-glm, xolotl-qwen, qwen4, comfyui,
  comfyui-1a, comfyui-1b, acexl (music), qwen3-tts, avatar, mocap, recon, jasna, thedaw, solidcraft,
  isaacsim, shotophop, gaming, lab, card-test-a/b. `box_status` shows which ones are up.
- Never stop, evict or force anything another runtime or person holds. If the cards are busy, say who
  holds them and until when, and offer to queue or retry.
- Night window (1-7 AM ET) is for long batch jobs; daytime the box is Cody's.

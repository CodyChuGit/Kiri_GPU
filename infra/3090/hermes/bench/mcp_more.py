#!/usr/bin/env python3
"""Extra box-mcp checks: voice accuracy (EN/ZH/mixed), concurrency, job_cancel, huge outputs, bad args."""
import json, sys, time, threading, difflib, importlib.util
spec = importlib.util.spec_from_file_location("s", __file__.replace("mcp_more.py", "mcp_lib.py")); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
c = L.Client()
fails = 0
def report(ok, label, extra=""):
    global fails; fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {label} {extra}")
# voice accuracy
sents = [("en", "The quick brown fox jumps over the lazy dog."),
         ("en", "Hermes runs on two RTX 3090 cards in Cody's basement."),
         ("en", "Please remind me at seven thirty to check the render queue."),
         ("zh", "今天天气很好，我们去公园散步吧。"),
         ("mixed", "我今天用 ComfyUI 生成了一张 red fox 的图片。")]
for lang, text in sents:
    dt, v = c.call("speak", {"text": text})
    if v.get("state") != "done": report(False, f"speak {lang}", json.dumps(v)[:200]); continue
    audio_s = None
    dt2, t = c.call("transcribe", {"path": v["outputs"][0]})
    got = t.get("result", {}).get("text", "")
    norm = lambda s: "".join(ch.lower() for ch in s if ch.isalnum())
    sim = difflib.SequenceMatcher(None, norm(text), norm(got)).ratio()
    report(sim > 0.85, f"voice {lang:5} speak {dt:5.1f}s asr {dt2:4.1f}s sim {sim:.2f}", f"-> {got!r}")
# concurrency: 3 speak + 2 transcribe at once
res = []
def job(name, args):
    cc = L.Client(); t = time.time(); dt, v = cc.call(name, args); res.append((name, v.get("state"), time.time() - t))
first = c.call("speak", {"text": "Concurrency check."})[1]["outputs"][0]
th = [threading.Thread(target=job, args=("speak", {"text": f"Parallel sentence number {i}."})) for i in range(3)]
th += [threading.Thread(target=job, args=("transcribe", {"path": first})) for _ in range(2)]
t0 = time.time(); [x.start() for x in th]; [x.join() for x in th]
report(all(s == "done" for _, s, _ in res), f"5 voice calls at once in {time.time()-t0:.1f}s", str([(n, s, round(d, 1)) for n, s, d in res]))
# job_cancel on a long speak
dt, v = c.call("speak", {"text": "This is a long sentence. " * 30, "wait_secs": 0})
jid = v["id"]; time.sleep(2)
dt, cv = c.call("job_cancel", {"id": jid}); dt, st = c.call("job_status", {"id": jid})
report(st.get("state") == "cancelled", "job_cancel stops a running speak", json.dumps(cv)[:120])
# job_wait returns while running
dt, v = c.call("speak", {"text": "Waiting test sentence for job wait.", "wait_secs": 0})
dt, w = c.call("job_wait", {"id": v["id"], "secs": 1})
report(w.get("state") == "running" and dt < 5, f"job_wait timeout returns running ({dt:.1f}s)")
dt, w = c.call("job_wait", {"id": v["id"], "secs": 120})
report(w.get("state") == "done", "job_wait until done"); L.save_last(v["id"])
# huge outputs
dt, v = c.call("logs", {"target": "kiri-sched", "lines": 2000})
report(len(json.dumps(v)) < 60000 and len(v.get("log", "")) > 1000, f"logs 2000 lines capped ({len(json.dumps(v))} bytes)")
dt, v = c.call("exchange_read", {"path": "hermes/test/a.txt", "max_bytes": 10**12})
report("text" in v, "exchange_read huge max_bytes")
# bad args (schema errors should be clean)
for name, args in [("speak", {}), ("exchange_read", {"path": 5}), ("job_wait", {"id": "x", "secs": -1}), ("image_generate", {"prompt": "x", "width": "wide"})]:
    dt, v = c.call(name, args)
    report(isinstance(v, dict) and ("rpc_error" in v or "error" in v or v.get("isError")), f"bad args {name} {args} -> clean error", json.dumps(v)[:150])
print(f"\n{fails} failure(s)")

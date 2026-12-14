import json, time, threading, importlib.util, subprocess, os, urllib.request
spec = importlib.util.spec_from_file_location("s", os.path.dirname(__file__) + "/mcp_lib.py"); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
c = L.Client(); fails = 0
def report(ok, label, extra=""):
    global fails; fails += not ok; print(f"{'PASS' if ok else 'FAIL'} {label} {extra}")
old = open("/tmp/claude-1000/hb/lastjob").read().strip()
dt, v = c.call("job_status", {"id": old}); report(v.get("state") == "done", f"job from before restart readable ({old})")
dt, v = c.call("logs", {"target": "rt-research", "lines": 5}); report(len(v.get("log", "")) > 20, "docker logs rt-research now returns text")
res = []
def job(name, args):
    cc = L.Client(); t = time.time(); dt, v = cc.call(name, args); res.append((name, v.get("state"), round(time.time() - t, 1), (v.get("error") or "")[:80]))
th = [threading.Thread(target=job, args=("speak", {"text": f"Parallel sentence number {i}."})) for i in range(3)]
t0 = time.time(); [x.start() for x in th]; [x.join() for x in th]
report(all(s == "done" for _, s, _, _ in res), f"3 speak at once in {time.time()-t0:.1f}s (queued)", str(res))
print(f"\n{fails} failure(s)")

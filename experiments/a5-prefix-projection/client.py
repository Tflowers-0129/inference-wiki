"""Serial loopback SSE probe. Always prime the same two 128-token blocks."""
import http.client
import json
from pathlib import Path
import sys
import time

base = [362,425] * 128
conn = http.client.HTTPConnection("127.0.0.1", 18271, timeout=180)

def post(path, data):
    conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError((response.status, response.read()[:1200]))
    return response

def reset():
    for _ in range(10):
        if json.loads(post("/reset_prefix_cache", {}).read())["success"]:
            return
        time.sleep(0.05)
    raise RuntimeError("cache still in use")

def generate(last, count, buffer=False):
    data = {"model":"wiki", "prompt":base+[last], "max_tokens":count, "ignore_eos":True,
            "temperature":0.0, "stream":True, "stream_options":{"include_usage":True},
            "return_token_ids":True, "add_special_tokens":False}
    if buffer:
        data.update(stop=["#never-matches-this-output#"], include_stop_str_in_output=False)
    events, usage, done = [], None, False
    start = time.perf_counter_ns()
    with post("/v1/completions", data) as response:
        for line in response:
            dt = time.perf_counter_ns() - start
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                done_ns = dt
                continue
            item = json.loads(payload)
            if item.get("usage"):
                usage = item["usage"]
                metrics = item.get("metrics", {})
            for choice in item["choices"]:
                events.append({"ns":dt,"ids":choice.get("token_ids") or [],
                               "text":choice.get("text",""),"finish":choice.get("finish_reason")})
    ids = [i for e in events for i in e["ids"]]
    assert done and len(ids) == count and usage["completion_tokens"] == count, (events,usage)
    assert usage["prompt_tokens"] == 257 and usage.get("prompt_tokens_details") is not None, usage
    return {"events":events, "done_ns":done_ns, "usage":usage, "ids":ids, "server":metrics}

def trial(arm, phase, number):
    reset()
    primer = generate(362, 1)
    assert primer["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    if arm == "miss":
        reset()
    if phase == "profile":
        post("/start_profile", {"profile_prefix":arm}).read()
    try:
        r = generate(356, 4)
    finally:
        if phase == "profile":
            post("/stop_profile", {}).read()
    print(phase,number,arm,r["usage"],r["ids"], flush=True)
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == (0 if arm == "miss" else 256)
    return dict(phase=phase, number=number, arm=arm, **r)

def main(out):
    reference = None
    with (out / "requests.jsonl").open("x") as f:
        for phase, pairs in (("check",1),("warmup",3),("timed",24),("profile",1)):
            for i in range(pairs):
                for arm in (("miss","hit") if i%2==0 else ("hit","miss")):
                    r = trial(arm,phase,i)
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                    if reference is None:
                        reference = r["ids"]
                    assert r["ids"] == reference, (r,reference)
    # Separate observational control for streaming. No profiler during this check.
    with (out / "buffer.jsonl").open("x") as f:
        for i in range(8):
            for buffered in ((False,True) if i%2==0 else (True,False)):
                reset()
                generate(362, 1)
                r = generate(356,4,buffered)
                print(json.dumps(dict(number=i, buffered=buffered, **r),ensure_ascii=False),file=f,flush=True)
                assert r["ids"] == reference and r["usage"]["prompt_tokens_details"]["cached_tokens"]==256
    conn.close()

if __name__ == "__main__":
    main(Path(sys.argv[1]))

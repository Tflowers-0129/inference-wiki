"""Replay A/B/C at +0/+20/+40 ms. Each worker occupies one HTTP permit."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import itertools
import json
from pathlib import Path
import sys
import time

import client

now = time.perf_counter_ns
body = json.dumps(dict(model="wiki", prompt=client.base+[356], max_tokens=5, ignore_eos=True,
                       temperature=0, stream=True, stream_options=dict(include_usage=True),
                       return_token_ids=True, add_special_tokens=False))


def request(origin, ready, index):
    events = []
    usage = None
    done = None
    conn = http.client.HTTPConnection("127.0.0.1", 18271, timeout=120)
    sent = now() - origin
    try:
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise RuntimeError(resp.status)
            for line in resp:
                t = now() - origin
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = t
                    continue
                item = json.loads(payload)
                if item.get("usage"):
                    usage = item["usage"]
                for c in item["choices"]:
                    events.append(dict(ns=t, ids=c["token_ids"], text=c["text"], finish=c["finish_reason"]))
    finally:
        conn.close()
    return dict(request="ABC"[index], target=index*20_000_000, ready=ready, sent=sent,
                done=done, events=events, usage=usage, closed=now()-origin)


def wave(limit):
    # A single producer owns arrival timestamps. The FIFO pool caps live requests.
    with ThreadPoolExecutor(max_workers=limit) as pool:
        jobs = []
        origin = now()
        for index in range(3):
            target = origin + index*20_000_000
            if (remaining := target-now()) > 0:
                time.sleep(remaining/1e9)
            ready = now()-origin
            jobs.append(pool.submit(request, origin, ready, index))
        return [job.result() for job in jobs]


def main(out):
    with (out/"permits.jsonl").open("x") as f:
        reference = None
        for phase, reps in [("check",1), ("warmup",3), ("timed",12), ("profile",1)]:
            for rep, order in zip(range(reps), itertools.cycle(itertools.permutations([1,2,3]))):
                for limit in order:
                    client.reset()
                    primer = client.generate(362,1)
                    assert primer["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                    if phase == "profile":
                        client.post("/start_profile", {"profile_prefix":f"permits{limit}"}).read()
                    try:
                        group = wave(limit)
                    finally:
                        if phase == "profile":
                            client.post("/stop_profile", {}).read()
                    print(json.dumps(dict(phase=phase, rep=rep, limit=limit, group=group)),file=f,flush=True)
                    for row in group:
                        ids = [i for e in row["events"] for i in e["ids"]]
                        if reference is None:
                            reference = ids
                        assert ids == reference and len(ids) == 5 and row["done"]
                        assert row["usage"]["prompt_tokens_details"]["cached_tokens"] == 256
                    print(phase,rep,limit,reference,[(r['sent']-r['ready'])//1000000 for r in group],flush=True)
    client.conn.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))

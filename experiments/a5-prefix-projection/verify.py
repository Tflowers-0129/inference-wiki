"""Recompute client, kernel and NPU event statistics using only the public files."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent


def integrity():
    manifest = json.loads((HERE / "manifest.json").read_text())
    files = manifest["run files SHA256"]
    pictures = manifest["screenshots"]
    for name, digest in files.items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    for name, hashes in pictures.items():
        image = HERE.parents[1] / "dist" / "assets" / name
        assert sha256(image.read_bytes()).hexdigest() == hashes["png_sha256"], name
    print(f"Verified {len(files)} run files and {len(pictures)} Insight screenshots")


def readlines(name):
    return [json.loads(line) for line in (HERE / name).read_text().splitlines()]


def dist(data):
    q1, mid, q3 = quantiles(data, n=4, method="inclusive")
    return f"{mid:.3f} [{q1:.3f}, {q3:.3f}]"


def summarize(rows):
    times = [[e["ns"]/1e6 for e in r["events"]] for r in rows]
    gaps = [b-a for t in times for a, b in zip(t, t[1:])]
    first = [t[0] for t in times]
    content = [next(x["ns"] for x in r["events"] if x["text"])/1e6 for r in rows]
    tpot = [(t[-1]-t[0])/3 for t in times]
    done = [r["done_ns"]/1e6 for r in rows]
    print("n, first ID, first text, TPOT, pooled ITL, [DONE] (ms), output/s during R2:")
    print(len(rows), *map(dist, [first, content, tpot, gaps, done]), f"{4000*len(rows)/sum(done):.3f}")


def service():
    records = readlines("requests.jsonl")
    samples = readlines("buffer.jsonl")
    assert Counter(x["phase"] for x in records) == dict(check=2, warmup=6, timed=48, profile=2)
    assert len(samples) == 16
    for r in records + samples:
        events = r["events"]
        assert [e["ids"] for e in events] == [[362],[425],[362],[425]]
        texts = ["", "", "", " A B A B"] if r.get("buffered") else [" A"," B"," A"," B"]
        assert [e["text"] for e in events] == texts
        assert events[-1]["finish"] == "length" and events[-1]["ns"] <= r["done_ns"]
        usage = r["usage"]
        assert (usage["prompt_tokens"], usage["completion_tokens"]) == (257,4)
        assert usage["prompt_tokens_details"]["cached_tokens"] == (0 if r.get("arm") == "miss" else 256)
    by_arm = {}
    for arm in ("miss", "hit"):
        rows = [r for r in records if r["phase"] == "timed" and r["arm"] == arm]
        assert [r["number"] for r in rows] == list(range(24))
        print(arm)
        summarize(rows)
        by_arm[arm] = [r["events"][0]["ns"] for r in rows]
    diffs = [(a-b)/1e6 for a,b in zip(by_arm["miss"], by_arm["hit"])]
    print("paired first ID miss - hit (ms)", dist(diffs), "positive", sum(x>0 for x in diffs))
    for stop in (False, True):
        rows = [r for r in samples if r["buffered"] is stop]
        assert [r["number"] for r in rows] == list(range(8))
        print("stop",stop)
        summarize(rows)


def traces(data):
    for key, trace in sorted(data["service"].items()):
        n = 1 if key.startswith("hit") else 257
        assert [r["q_rows"] for r in trace["rounds"]] == [n,1,1,1]
        assert [(r["fia_count"],r["reduce"],r["gather"]) for r in trace["rounds"]] == [(36,73,1)]*4
        assert sum(x["launches_by_time_window"] for x in trace["rounds"]) == 296
        rows = trace["layer0"]["events"]
        attn, = [x for x in rows if x["name"] == "FusedInferAttentionScore"]
        assert attn["lane"] == "61" and attn["inputs"].split(";")[0] == f"{n},16,128"
        group = [x for x in rows if "count" in x]
        assert [(r["name"],r["count"]) for r in group] == [
            (f"hcom_allReduce_AicpuKernel_503_{i}_1",n*4096) for i in (1,2)]
        assert len([x for x in rows if x["name"]=="EVENT WAIT" and x["lane"]=="61"]) == 2
        print(key, "FIA task", attn["task"], "projection/FIA/KV/AR (us)",
              [x.get("csv_us",x["us"]) for x in rows if "count" in x or
               x.get("op") in ("MatMulV3","FusedInferAttentionScore","ScatterPaKvCache")])
        print("pos to post_update (ms)",
              [round((r["markers"][-1]["start"]+r["markers"][-1]["us"])/1000,3) for r in trace["rounds"]])


def projection(data):
    report = json.loads((HERE/"projection.json").read_text())
    assert [(x["matched"],x["unequal_to_oracle"]) for x in report["checks"]] == [(2048,0),(65536,0)]
    assert len({x["row0"] for x in report["checks"]}) == 1
    for case, trace in sorted(data["projection"].items()):
        m, kind = trace["m"], trace["dtype"]
        rows = [r for r in report["samples"] if r["m"] == m and r["dtype"] == kind]
        assert [x["rep"] for x in rows] == list(range(40)) and all(x["calls"]==20 for x in rows)
        print(case,"us/call",dist([x["elapsed_ms"]*1000/x["calls"] for x in rows]))
        steps = trace["steps"]
        assert [s["step"] for s in steps] == list(range(1,6))
        expected = (["AscendQuantV2"] if kind == "bf16" else [])+["QuantBatchMatmulV3"]
        assert all([x["op"] for x in s["kernels"]] == expected for s in steps)
        for i, op in enumerate(expected):
            kernels = [s["kernels"][i] for s in steps]
            print(op, "us", dist([x["us"] for x in kernels]), "AIC read (GB/s)",
                  median(x["aic_main_mem_read_GBs"] for x in kernels))


def permits():
    waves = readlines("permits.jsonl")
    summary = json.loads((HERE/"permits-trace.json").read_text())
    assert Counter(x["phase"] for x in waves) == dict(check=3,warmup=9,timed=36,profile=3)
    for wave in waves:
        assert [r["request"] for r in wave["group"]] == list("ABC")
        for i, row in enumerate(wave["group"]):
            assert row["target"] == i*20000000
            assert row["usage"]["prompt_tokens_details"]["cached_tokens"] == 256
            assert (row["usage"]["prompt_tokens"],row["usage"]["completion_tokens"]) == (257,5)
            assert [x["ids"] for x in row["events"]] == [[362],[425],[362],[425],[362]]
            assert [x["text"] for x in row["events"]] == [" A"," B"," A"," B"," A"]
            assert row["events"][-1]["finish"] == "length"
            seq = [row["ready"],row["sent"],*(x["ns"] for x in row["events"]),row["done"],row["closed"]]
            assert seq == sorted(seq)
            assert sum(other["sent"] <= row["sent"] < other["closed"] for other in wave["group"]) <= wave["limit"]
    for n in (1,2,3):
        timed = [w["group"] for w in waves if w["phase"]=="timed" and w["limit"]==n]
        assert len(timed) == 12
        first_ok = both = 0
        gaps = []
        print("permits",n, "client queue, from POST, from arrival, TPOT (ms)")
        for position in range(3):
            samples = []
            for group in timed:
                r = group[position]
                t = [e["ns"] for e in r["events"]]
                gaps += [(b-a)/1e6 for a,b in zip(t,t[1:])]
                values = [r["sent"]-r["ready"], t[0]-r["sent"], t[0]-r["ready"], (t[-1]-t[0])/4]
                first_ok += values[2] <= 100_000_000
                both += values[2] <= 100_000_000 and values[3] <= 30_000_000
                samples.append([x/1e6 for x in values])
            print("ABC"[position], *(dist(vals) for vals in zip(*samples)))
        duration = [max(r["done"] for r in g)-g[0]["ready"] for g in timed]
        print("first / both",first_ok,both,"of 36, ITL",dist(gaps),
              "burst output/s",round(180e9/sum(duration),3), "duration",dist([x/1e6 for x in duration]))
        rows = [[r["q"] for r in summary[f"{n}_{rank}"]["rounds"]] for rank in (0,1)]
        assert rows[0] == rows[1] and sum(rows[0]) == 15
        print("profiled Q rows",rows[0])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    integrity()
    service()
    events = json.loads((HERE/"events.json").read_text())
    traces(events)
    projection(events)
    permits()

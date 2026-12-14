"""Replay the same small workload on a running vLLM completions endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
import math
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen


def request_one(endpoint, model, case, limit, timeout, origin):
    def now_ms():
        return (time.perf_counter() - origin) * 1000

    body = {
        "model": model, "prompt": case["prompt"], "max_tokens": limit,
        "temperature": 0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True}, "return_token_ids": True,
    }
    request = Request(endpoint, json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "X-Request-Id": case["id"],
    })
    row = {**case, "events": [], "token_ids": [], "sent_ms": now_ms()}
    done = False
    try:
        with urlopen(request, timeout=timeout) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                received = now_ms()
                if payload == b"[DONE]":
                    row["done_ms"] = received
                    done = True
                    break
                message = json.loads(payload)
                if message.get("error"):
                    raise ValueError(str(message["error"]))
                row["server_id"] = message["id"]
                if message.get("usage"):
                    row["usage"] = message["usage"]
                    row["usage_ms"] = received
                for choice in message["choices"]:
                    ids = choice.get("token_ids") or []
                    row["token_ids"].extend(ids)
                    row["events"].append({"ms": received, "text": choice.get("text") or "",
                                          "token_ids": ids, "finish_reason": choice.get("finish_reason")})
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
        if not done or row.get("finish_reason") != "length":
            raise ValueError("Incomplete stream or unexpected finish reason")
        if len(row["token_ids"]) != limit or row.get("usage", {}).get("completion_tokens") != limit:
            raise ValueError("Output token IDs, usage and requested length must agree")
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
        row["error"] = str(error)
    row["end_ms"] = now_ms()
    return row


def run(args):
    if args.count < 1 or args.output_tokens < 2 or not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError("Use a positive count and rate and at least two output tokens")
    cases = [{"id": f"dbo-{i:04d}", "planned_ms": i * 1000 / args.rate,
              "prompt": f"List three integers greater than {i + 20}. Answer:"}
             for i in range(args.count)]
    # Record receipt times on the client, independently from the server clocks.
    origin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.count) as pool:
        futures = []
        for case in cases:
            delay = origin + case["planned_ms"] / 1000 - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(pool.submit(request_one, args.endpoint, args.model, case,
                                       args.output_tokens, args.timeout, origin))
        rows = [future.result() for future in futures]
    report = {"model": args.model, "output_tokens": args.output_tokens, "rate": args.rate,
              "duration_ms": max(row["end_ms"] for row in rows), "requests": rows}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return any("error" in row for row in rows)


def summarize(report):
    rows = report["requests"]
    ttfts, tpots, gaps = [], [], []
    for row in rows:
        arrivals = [event["ms"] for event in row["events"] if event["text"]]
        if "error" in row or not arrivals:
            continue
        ttfts.append(arrivals[0] - row["sent_ms"])
        tpots.append((arrivals[-1] - arrivals[0]) / (len(row["token_ids"]) - 1))
        gaps.extend(right - left for left, right in zip(arrivals, arrivals[1:]))
    success = sum("error" not in row for row in rows)
    def median(samples):
        return statistics.median(samples) if samples else None

    return {
        "sent": len(rows), "success": success, "visible_requests": len(ttfts),
        "successful_requests_per_s": 1000 * success / report["duration_ms"],
        "output_token_per_s": 1000 * success * report["output_tokens"] / report["duration_ms"],
        "median_visible_ttft_ms": median(ttfts), "median_request_tpot_ms": median(tpots),
        "pooled_visible_event_gap_count": len(gaps), "median_visible_event_gap_ms": median(gaps),
    }


def compare(args):
    left, right = (json.loads(p.read_text()) for p in (args.off, args.on))
    if any(left[key] != right[key] for key in ("model", "output_tokens", "rate")):
        raise ValueError("Model, output length and offered load must match")
    before, after = left["requests"], right["requests"]
    if len(before) != len(after):
        raise ValueError("Different request counts")
    mismatches = []
    for a, b in zip(before, after):
        if any(a[key] != b[key] for key in ("id", "prompt", "planned_ms")):
            raise ValueError("Different workload or request order")
        if ("error" in a or "error" in b or a["token_ids"] != b["token_ids"] or
            a.get("finish_reason") != b.get("finish_reason") or
            ''.join(e["text"] for e in a["events"]) !=
            ''.join(e["text"] for e in b["events"])):
            mismatches.append(a["id"])
    print(json.dumps({"failed_or_mismatched_ids": mismatches,
                      "off": summarize(left), "on": summarize(right)}, indent=2))
    return bool(mismatches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    replay = modes.add_parser("run", help="Send greedy streaming requests; preserve individual results")
    replay.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/completions")
    replay.add_argument("--model", required=True)
    replay.add_argument("--count", type=int, default=32)
    replay.add_argument("--rate", type=float, default=64, help="Scheduled requests per second")
    replay.add_argument("--output-tokens", type=int, default=32)
    replay.add_argument("--timeout", type=float, default=120, help="Socket timeout in seconds")
    replay.add_argument("--out", type=Path, required=True)
    pair = modes.add_parser("compare", help="Check outputs by request and print descriptive client metrics")
    pair.add_argument("off", type=Path)
    pair.add_argument("on", type=Path)
    arguments = parser.parse_args()
    raise SystemExit(run(arguments) if arguments.mode == "run" else compare(arguments))

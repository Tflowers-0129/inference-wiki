"""Extract only the teaching windows from the two original profiler exports.

Use Python 3.9+ without -O. Do not publish arbitrary service logs or full traces.
"""
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path
import sys

FIA = "FusedInferAttentionScore"
GROUP = "Group group_name_3 Communication"
AR = "hcom_allReduce_AicpuKernel"
AG = "hcom_allGather_AicpuKernel"


def ts(x):
    return Decimal(x.get("ts", x.get("Start Time(us)")))


def end(x):
    return ts(x) + Decimal(str(x.get("dur", x.get("Duration(us)"))))


def label(row, base):
    return dict(op=row["Type"], stream=row["Stream ID"], task=row["Task ID"],
                start=float(ts(row) - base), us=float(row["Duration(us)"]),
                inputs=row["Input Shapes"].strip('"'), outputs=row["Output Shapes"].strip('"'))


class Trace:
    def __init__(self, directory):
        directory = directory / "ASCEND_PROFILER_OUTPUT"
        self.sha = {}
        for name in ("kernel_details.csv", "trace_view.json"):
            self.sha[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        with (directory / "kernel_details.csv").open(encoding="utf-8-sig") as f:
            self.kernels = sorted(csv.DictReader(f), key=ts)
        events = json.loads((directory / "trace_view.json").read_bytes())
        self.threads = {(x["pid"], x["tid"]): x["args"]["name"] for x in events
                        if x["ph"] == "M" and x["name"] == "thread_name"}
        self.ops = sorted((x for x in events if x["ph"] == "X"), key=ts)
        self.starts = {x["id"]: x for x in events if x["name"] == "torch_to_npu" and x["ph"] == "s"}
        self.flows = {(x["pid"], x["tid"], ts(x)): x["id"] for x in events
                      if x["name"] == "torch_to_npu" and x["ph"] == "f"}

    def flow(self, event, base):
        """Source endpoint on the local PyTorch thread, relative to the panel origin."""
        key = event["pid"], event["tid"], ts(event)
        start = self.starts[self.flows[key]]
        return float(ts(start) - base)

    def layer_zero(self, rows, m):
        first = next(x for x in rows if x["Type"] == "RmsNorm")
        last = [x for x in rows if x["Type"] == "AddRmsNormBias"][1]
        base = ts(first)
        selected = [x for x in rows if base <= ts(x) < ts(last)]
        dims = [f"{m},4096;3072,4096", f"{m},2048;4096,2048",
                f"{m},4096;12288,4096", f"{m},6144;4096,6144"]
        assert [r["Input Shapes"].strip('"') for r in selected if r["Type"] == "MatMulV3"] == dims
        lookup = {(r["Stream ID"], r["Task ID"], ts(r)): r for r in selected}
        lanes = []
        for x in self.ops:
            if not base <= ts(x) < ts(last):
                continue
            name = x["name"]
            lane = self.threads.get((x["pid"], x["tid"]), "")
            args = x.get("args", {})
            row = dict(start=float(ts(x) - base), us=x["dur"], name=name)
            if lane.startswith("Stream "):
                stream = lane.split()[1]
                task = str(args["Task Id"])
                row.update(lane=stream, task=task)
                k = lookup.get((stream, task, ts(x)))
                if k:
                    assert k["Name"] == name and abs(float(k["Duration(us)"]) - x["dur"]) <= 0.0011
                    row.update(op=k["Type"], inputs=k["Input Shapes"].strip('"'),
                               csv_us=float(k["Duration(us)"]))
                    if k["Type"] in (FIA, "MatMulV3", "ScatterPaKvCache"):
                        row["flow_start"] = self.flow(x, base)
            elif lane == GROUP:
                assert args["count"] == 4096*m and args["data_type"] == "BFP16" and args["rank_size"] == 2
                row.update(lane=GROUP, count=args["count"], dtype=args["data_type"], rank_size=2)
            elif x.get("cat") == "cpu_op" and name in (
                    "vllm::all_reduce", "vllm::unified_attention_with_output", "vllm::npu_rotary_embedding"):
                row.update(lane="Host", thread=x["tid"])
            else:
                continue
            lanes.append(row)
        assert [x["name"] for x in lanes if x["lane"] == GROUP] == [f"{AR}_503_{i}_1" for i in (1, 2)]
        assert sum("op" in x for x in lanes) == len(selected) - 2
        assert sum(x["lane"] == "Host" for x in lanes) == 4
        assert [x["op"] for x in lanes if x.get("op") in ("MatMulV3", "ScatterPaKvCache", FIA)] == [
            "MatMulV3", "ScatterPaKvCache", FIA, "MatMulV3", "MatMulV3", "MatMulV3"]
        return dict(origin="RmsNorm", next_norm_us=float(ts(last)-base), events=lanes)

    def request(self, m, rank):
        kernels = self.kernels
        assert {r["Device_id"] for r in kernels} == {str(rank)}
        starts = [i for i, x in enumerate(kernels) if x["Type"] == "_prepare_pos_seq_lens_kernel"]
        assert len(starts) == 4
        # Asynchronous launch streams may cross round markers on Stream 61.
        assert sum(r["Type"] == "HcclLaunchAicpuKernel" for r in kernels) == 296
        rounds = []
        for j, (a, b) in enumerate(zip(starts, starts[1:]+[len(kernels)])):
            rows = kernels[a:b]
            groups = [r for r in rows if r["Stream ID"] == "N/A"]
            assert [r["Type"] for r in groups] == [AR]*73+[AG]
            assert [r["Name"] for r in groups] == [
                f'{r["Type"]}_503_{j*74+i}_1' for i, r in enumerate(groups)]
            attn = [r for r in rows if r["Type"] == FIA]
            n = m if not j else 1
            assert len(attn) == 36 and all(r["Input Shapes"].strip('"').startswith(f"{n},16,128;") for r in attn)
            keep = ["_prepare_pos_seq_lens_kernel", "_gather_block_tables_kernel", "_compute_slot_mappings_kernel",
                    "_categorical_prepare_mass_kernel", "_categorical_sample_kernel", "_post_update_kernel"]
            events = [label(r, ts(rows[0])) for r in rows if r["Type"] in keep]
            assert [x["op"] for x in events] == keep and all(x["stream"] == "61" for x in events)
            assert events[2]["inputs"].split(";")[2] == str(n)
            launches = sum(r["Type"] == "HcclLaunchAicpuKernel" for r in rows)
            rounds.append(dict(round=j+1, q_rows=n, fia_count=len(attn), reduce=73, gather=1,
                               launches_by_time_window=launches,
                               first=groups[0]["Name"], last=groups[-1]["Name"], markers=events))
            if j == 0:
                layer = self.layer_zero(rows, m)
        return dict(rank=rank, sha256=self.sha, rounds=rounds, layer0=layer)

    def projection(self, m, dtype):
        steps = []
        for i in range(1, 6):
            kernels = [x for x in self.kernels if int(x["Step Id"]) == i]
            name = f"proj_{m}_{dtype}_step{i}"
            scope, = [x for x in self.ops if x["name"] == name]
            base = ts(scope)
            ops = [label(x, base) for x in kernels]
            expected = (["AscendQuantV2"] if dtype == "bf16" else []) + ["QuantBatchMatmulV3"]
            assert [x["op"] for x in ops] == expected
            assert ops[-1]["inputs"] == f"{m},4096;4096,2048;2048;2048"
            assert ops[-1]["outputs"] == f"{m},2048"
            for k, op in zip(kernels, ops):
                event, = [x for x in self.ops if ts(x) == ts(k) and x["name"] == k["Name"]
                          and str(x.get("args", {}).get("Task Id")) == k["Task ID"]]
                assert op["stream"] == "61" and self.threads[event["pid"], event["tid"]] == "Stream 61"
                op.update(flow_start=self.flow(event, base), aic_main_mem_read_GBs=float(k["aic_main_mem_read_bw(GB/s)"]),
                          formats=k["Input Formats"], dtypes=k["Input Data Types"], out_dtype=k["Output Data Types"])
                assert 0 <= op["flow_start"] < scope["dur"] and op["flow_start"] <= op["start"]
            host = [dict(name=x["name"], start=float(ts(x)-base), us=x["dur"]) for x in self.ops
                    if base <= ts(x) < end(scope) and x["name"] in ("vllm::quantize", "npu::npu_quant_matmul")]
            assert len(host) == len(ops)
            steps.append(dict(step=i, host=host, kernels=ops))
        return dict(m=m, dtype=dtype, sha256=self.sha, steps=steps)


def scan(source):
    result = {}
    for directory in sorted(source.iterdir()):
        if not directory.name.endswith("_ascend_pt"):
            continue
        parts = directory.name.split("_")
        if parts[0] in ("miss", "hit"):
            arm, rank = parts[:2]
            key = f"{arm}_{rank}"
            item = Trace(directory).request(257 if arm == "miss" else 1, int(rank[4:]))
        elif parts[0] == "proj":
            key = "_".join(parts[:3])
            item = Trace(directory).projection(int(parts[1]), parts[2])
        else:
            continue
        assert key not in result
        result[key] = item
    assert len(result) == 4
    return result


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable assertions for the capture checks.")
    service, quant = map(Path, sys.argv[1:])
    print(json.dumps(dict(service=scan(service), projection=scan(quant)), indent=2))

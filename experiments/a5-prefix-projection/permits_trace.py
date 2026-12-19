"""Extract forward boundaries from each permits/limit/rank. No request ID inference."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys


def read(path, rank):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert {r["Device_id"] for r in rows} == {str(rank)}
    start = lambda r: Decimal(r["Start Time(us)"])
    rows.sort(key=start)
    prep = [i for i,r in enumerate(rows) if r["Type"] == "_prepare_pos_seq_lens_kernel"]
    base = start(rows[prep[0]])
    out = []
    for a,b in zip(prep, prep[1:]+[len(rows)]):
        segment = rows[a:b]
        def match(op):
            return [r for r in segment if r["Type"] == op]
        q = int(rows[a]["Input Shapes"].strip('"').split(";")[0])
        attn = match("FusedInferAttentionScore")
        assert len(attn) == 36 and all(x["Input Shapes"].strip('"').startswith(f"{q},16,128;") for x in attn)
        reduce = match("hcom_allReduce_AicpuKernel")
        gather, = match("hcom_allGather_AicpuKernel")
        assert len(reduce) == 73
        sample, = match("_categorical_sample_kernel")
        update, = match("_post_update_kernel")
        assert start(rows[a]) < start(attn[0]) < start(attn[-1]) < start(sample) < start(update)
        assert all(r["Stream ID"] == "61" for r in (rows[a], *attn, sample, update))
        out.append(dict(q=q, start=float(start(rows[a])-base), end=float(
            start(update)+Decimal(update["Duration(us)"])-base), prep=rows[a]["Task ID"],
            fia0=attn[0]["Task ID"], sample=sample["Task ID"], update=update["Task ID"],
            first=reduce[0]["Name"], last=gather["Name"]))
    assert sum(x["q"] for x in out) == 15
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), rounds=out)


def scan(directory):
    result = {}
    for n in (1,2,3):
        for rank in (0,1):
            filename, = directory.glob(f"permits{n}_rank{rank}_*pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
            info = read(filename, rank)
            result[f"{n}_{rank}"] = info
            identifiers = [(x["q"],x["first"],x["last"]) for x in info["rounds"]]
            if rank == 0:
                ref = identifiers
            else:
                assert ref == identifiers
    return result


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    print(json.dumps(scan(Path(sys.argv[1])),indent=2))

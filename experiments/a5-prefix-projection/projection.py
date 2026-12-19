"""A5 projection probe. Quantize only Qwen3-30B-A3B layer 0 locally."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from safetensors import safe_open
from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod

def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

@torch.inference_mode()
def main(model, out):
    out.mkdir()
    torch.npu.set_device(0)
    key = "model.layers.0.self_attn.o_proj.weight"
    shard = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"][key]
    with safe_open(model/shard, framework="pt") as f:
        original = f.get_tensor(key)
    assert list(original.shape) == [2048, 4096] and original.dtype == torch.bfloat16
    scale = original.float().abs().amax(1).clamp_min(1e-10) / 127
    w = (original.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    q = torch.randint(-63, 64, (32, 4096), generator=torch.Generator().manual_seed(1219), dtype=torch.int8)
    # Activations are exact multiples of the static step. Centered int8, zero bias.
    x = (q.float()/64).bfloat16()
    layer = SimpleNamespace(
        weight=w.T.contiguous().npu(), params_dtype=torch.bfloat16,
        aclnn_input_scale=torch.full((4096,),1/64,dtype=torch.bfloat16).npu(),
        aclnn_input_scale_reciprocal=torch.full((4096,),64,dtype=torch.bfloat16).npu(),
        aclnn_input_offset=torch.zeros(4096,dtype=torch.bfloat16).npu(),
        quant_bias=torch.zeros(2048,dtype=torch.int32).npu(), deq_scale=(scale/64).npu())
    # Exercise the installed apply() branch only. No checkpoint loader, TP or automatic NZ selection.
    method = object.__new__(AscendW8A8LinearMethod)
    method.quant_method = "ascend"
    inputs = {(m,k):t[:m].contiguous().npu() for m in [1,32] for k,t in (("bf16",x),("int8",q))}
    def run(case):
        return method.apply(layer, inputs[case])
    report = {"key":key, "shard":shard, "weight_sha256":digest(original),
              "w8_sha256":digest(w), "x8_sha256":digest(q), "weight_format":int(torch_npu.get_npu_format(layer.weight)),
              "torch":torch.__version__, "torch_npu":torch_npu.__version__,"checks":[], "samples":[]}
    for m in [1,32]:
        quant = torch.ops.vllm.quantize(inputs[m,"bf16"],layer.aclnn_input_scale,
                                       layer.aclnn_input_scale_reciprocal,layer.aclnn_input_offset)
        assert torch.equal(quant.cpu(),q[:m])
        a,b = run((m,"bf16")).cpu(),run((m,"int8")).cpu()
        assert torch.equal(a,b) and a.dtype==torch.bfloat16 and list(a.shape)==[m,2048]
        oracle = ((q[:m].int() @ w.int().T).float() * (scale/64)).bfloat16()
        err=(oracle.float()-a.float()).abs()
        torch.testing.assert_close(a, oracle, atol=0.0001, rtol=0.008)
        report["checks"].append(dict(m=m,matched=m*2048,oracle_max_abs=err.max().item(),
                                     unequal_to_oracle=err.count_nonzero().item(),output=digest(a),row0=digest(a[0])))
    assert report["checks"][0]["row0"] == report["checks"][1]["row0"]
    print("checked",report["checks"])
    cases = list(inputs)
    for _ in range(30):
        for case in cases:
            run(case)
    torch.npu.synchronize()
    calls=20
    for rep in range(40):
        for case in (cases if rep%2==0 else cases[::-1]):
            begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            begin.record()
            for _ in range(calls):
                y = run(case)
            end.record()
            end.synchronize()
            report["samples"].append(dict(rep=rep, m=case[0], dtype=case[1], calls=calls,
                                          elapsed_ms=begin.elapsed_time(end)))
    (out/"projection.json").write_text(json.dumps(report,indent=2)+"\n")
    p = torch_npu.profiler
    for case in cases:
        label = f"proj_{case[0]}_{case[1]}"
        conf = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                     aic_metrics=p.AiCMetrics.Memory, data_simplification=False)
        with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],
                       schedule=p.schedule(wait=0,warmup=1,active=5,repeat=1),
                       record_shapes=True, with_stack=False, experimental_config=conf,
                       on_trace_ready=p.tensorboard_trace_handler(str(out/"profiles"),worker_name=label)) as prof:
            for i in range(6):
                with torch.profiler.record_function(f"{label}_step{i}"):
                    run(case)
                torch.npu.synchronize()
                prof.step()
        print("saved",label)

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]).resolve())

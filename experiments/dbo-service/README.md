# 同一批请求关闭／开启 DBO 的服务对照

目标环境为已安装上游 vLLM 和 DeepEP 的两张兼容 CUDA GPU，使用 GPU ModelRunnerV2、DP2、TP1 和 EP。项目现存的 Ascend 记录覆盖其他特性。此目录提供发压客户端与取证方法，GPU 的性能和 Trace 仍待采集。[上游设计与 DP2 示例](https://github.com/vllm-project/vllm/blob/5df63a72/docs/design/dbo.md#L30-L42) · [V2 微批分支](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1888-L1898)

## 固定服务和输入

在同一主机分别启动两次服务。下例用已准备好的 DeepSeek-V2-Lite 本地权重，按实际位置设置 MODEL_DIR。先记录模型、tokenizer、代码及依赖的版本和校验值、两卡型号与互连。两次使用相同参数，ON 额外传入 `--enable-dbo`。示例关闭图捕获，以便沿正文的 eager 分支检查一轮；生产使用图时需另做一对同配置实验。

```bash
export MODEL_DIR=/models/DeepSeek-V2-Lite
export VLLM_USE_V2_MODEL_RUNNER=1
common=("$MODEL_DIR" --served-model-name dbo-moe --trust-remote-code
  --tensor-parallel-size 1 --data-parallel-size 2 --enable-expert-parallel
  --all2all-backend deepep_low_latency --dbo-decode-token-threshold 4
  --enforce-eager --max-model-len 512 --no-enable-prefix-caching)
vllm serve "${common[@]}"
# 结束 OFF 服务后，在同一对卡上启动 ON。
vllm serve "${common[@]}" --enable-dbo
```

每次启动都核对实际 Runner、专家通信后端和图设置。日志中检查 “Using V2 Model Runner”。ON 还要从两 rank 的本轮记录确认微批切片真正出现。低负载、DP 分配不均或微批门槛都可能让 ON 仍然跑整批。这时能记录服务观察，无法从这一轮检验拆批的效果。[Runner 选择](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/config/vllm.py#L702-L725) · [V2 的 DP 协调](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/dp_utils.py#L65-L138)

## 比较客户端记录

在 Wiki 仓库根目录运行。每次先用同一负载预热，等该轮全部结束且服务清空队列，再记录正式请求。以下命令在 OFF 服务上执行一次；ON 服务用同样命令，将 `--out` 改为另一文件。保留每次的原始输出。交错重复 OFF、ON，例如第一对 OFF→ON，下一对 ON→OFF，每档检查预热是否已到稳态。32 个短请求便于跟踪，持续容量需另延长观察窗口并覆盖目标业务的长度分布。

```bash
python3 experiments/dbo-service/probe.py run --model dbo-moe --out off-warm.json
python3 experiments/dbo-service/probe.py run --model dbo-moe --out off-1.json
# 两套配置各有一份正式结果后
python3 experiments/dbo-service/probe.py compare off-1.json on-1.json
```

默认共 32 条带唯一编号的固定提示词，每秒计划发送 64 条，每条 greedy 生成 32 个 token。服务按固定长度生成，真实业务的停止条件另测。客户端在首条计划发送前启动单调时钟，记录每次计划发送、实际提交 HTTP 请求、每个 SSE 输出事件到达和流结束的时间，以及各请求对应的服务响应 ID。相同序号在两边具有相同提示、计划时刻、输出上限。若修改 `--count`、`--rate` 或 `--output-tokens`，两侧一起改。保留实际发送偏差，确认压力没有被客户端延迟掩盖。

客户端把文本增量拼回整段，并逐请求比较输出 token ID、文本和停止原因，核对 token 数与 usage。即使两次 SSE 分组不同，只要请求生成的是同一串 ID，仍可核对输出。TTFT 取从发送到首个可见文本的时间。每条请求的 TPOT 取末个与首个可见文本的时间差，除以全部生成 ID 数减一，再对有可见文本的成功请求取中位数。只收到一个非空文本事件时，两端是同一时刻，按此定义 TPOT 为 0；此时客户端没有观察到任何事件间隔，也无法分辨同一事件里各 ID 的设备生成时间。输出全是特殊 token 且没有可见文本的成功请求单计在 `success`，不会进入 `visible_requests`。每秒请求数与 token 数的分母覆盖从计划起点到最后一条流结束的整场时间。原始记录也保留带 token ID 的空文本、每个事件携带的 ID、usage 与结束标记的到达时间，可重算分位数并报告逐次波动。[服务返回增量 ID](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/entrypoints/openai/completion/serving.py#L357-L425)

## 把服务请求接回两张卡

两套服务在单独的采样轮都追加同样的 profiler 配置，分别指定自己的输出目录。使用已核查快照的 Torch profiler 参数，启动后预热；`start_profile` 和 `stop_profile` 之间重放同一组输入，等待所有相关 worker 的 Trace 写完。两组原始 Trace、启动参数、启动日志和客户端 JSON 计入实验归档。端点由具体部署控制，以下是同机实验的地址。[官方采样入口与 HTTP 端点](https://github.com/vllm-project/vllm/blob/5df63a72/docs/contributing/profiling.md#L55-L95)

```bash
# ON 的采样服务；OFF 去掉 --enable-dbo，并将 trace-on 换为 trace-off。
vllm serve "${common[@]}" --enable-dbo --profiler-config '{"profiler":"torch","torch_profiler_dir":"./trace-on"}'
# 另一个终端，预热后
curl -fsS -X POST http://127.0.0.1:8000/start_profile
python3 experiments/dbo-service/probe.py run --model dbo-moe --out on-traced.json
curl -fsS -X POST http://127.0.0.1:8000/stop_profile
```

用请求 ID 在服务日志找到对应的输出位置与调度 step，保存同轮两侧的请求顺序、实际行数、微批号、层号及专家分配计数。标准设备 Trace 未承诺带这些关联字段；若日志也缺失，需要在两组的采样轮加相同 Host 标记，把请求到行、行到微批的映射单独导出。由同一 Host 提交的对应关系或明确的 flow/event 关联 kernel。无法归属的事件保留未归属。将单层的首个 Dispatch 和最后所需的 Combine 接到整轮输出就绪，再向后追采样、服务入队和 HTTP 写出。客户端单调时钟可计算本地时延，只有经过时钟校准才可与设备时间直接相减。判定收益使用关闭 profiler 的重复服务测量。[项目的真实对照流程](../README.md#特性前后对照的固定流程)

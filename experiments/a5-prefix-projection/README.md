# 少算 256 行，首字早到多久？

**2026-12-19 · Ascend950DT**。同一个 Qwen3-8B 请求，从 257 个输入里复用 256 个，客户端首字中位数从 38.546 ms 变成 34.977 ms。两条路径都跑了完整的 36 层，首层输出投影和 FFN 后面的两次 AllReduce 也都还在。下面把请求、层和算子放在一起核对。

| 想复查的问题 | 对照与文件 |
| --- | --- |
| 命中前缀后，首轮还算几行？ | [前缀对照](#prefix) · [逐次请求](requests.jsonl) · [四份双卡采样窗口及投影事件](events.json) |
| 怎么把不同 rank 的同一条流放在一起？ | [MindStudio Insight 原图与核对方法](#insight) · [同尺度 SVG](../../dist/assets/a5-prefix-tp2.svg) |
| 矩阵乘前的量化去哪里了？ | [静态 W8A8](#projection) · [单卡逐组计时](projection.json) |
| 第一个 ID 到了，为什么还没字？ | [停止串](#stop) · [逐事件记录](buffer.jsonl) |
| 三个请求同时在途，为什么仍有超时？ | [客户端并发](#permits) · [逐组客户端记录](permits.jsonl) · [两卡各轮记录](permits-trace.json) |
| 如何复算和重跑？ | [命令及归档](#reproduce) · [环境、采样与文件校验值](manifest.json) · [十七章审视](../README.md#仍需独立验证的项目) |

<a id="prefix"></a>
## 从两张完整的 KV 页开始

用同一个服务、同两张卡。TP2、PP1、BF16、eager、无投机，最大模型长度和每轮 token 预算均为 1024，最多 4 条序列。这里每次只发一条请求。设置 `--block-size 128`，每卡 KV 预算 536870912 B。启动日志为 LBNHC，KV 容量 7168 个位置。单卡每位置的有效 KV 是 `36×2×4×128×2=73728 B`。56 个完整块能放 `56×128=7168` 个位置。容量不等于本轮请求读写量。

[服务启动参数](serve.sh)始终开启前缀缓存。[客户端](client.py)每次重置缓存，再给 R1 输入 `[362,425]×128 + [362]`，生成一个 ID。R2 输入 `[362,425]×128 + [356]`，只改最后一个 ID，贪心生成四个。两种处理只改变 R2 到来时前两页还在不在。

| R1 与 R2 之间 | R2 回报的缓存命中 | 第 0 层 Q 形状，每 rank | 第 0 层 K 和 V 各自的输入视图 | 每次层内归约的逻辑张量 |
| --- | ---: | --- | --- | ---: |
| 再清一次前缀缓存 | 0 | `[257,16,128]` | `[257,4,128]` | 2,105,344 B |
| 保留前缀缓存 | 256 | `[1,16,128]` | `[56,128,512]` | 8,192 B |

先做 1 对正确性检查，再预热 3 对，关闭 profiler 测 24 对，按 AB、BA 轮换。最后再开 profiler 各采 1 次，只包住 R2。58 条 R2 都是 257 个输入、4 个输出，ID 为 `[362,425,362,425]`，每条消息都带一个 ID 和一段非空文本，最后以 `length` 结束。这个检查只覆盖这组输入的贪心输出，不验证整池每一处物理地址。

### 服务时间与设备时间分开量

下表是关闭 profiler 的计时。每格给出中位数及四分位区间，使用线性插值的 inclusive 分位数。客户端在本机回环上从即将调用 HTTP POST 到读完 SSE 的 `data:` 行计时，复用客户端连接，无代理。每条请求分别用首末带 ID 消息之差除以 3 算 TPOT。ITL 汇合 24 条请求的 72 个相邻 ID 间隔。这里一个 ID 对应一条有文字的消息。`[DONE]` 另计，服务返回的 `server` 字段保留原值，不拿不同起点的时间相减。

| 客户端指标 / ms | 未命中 | 命中 256 |
| --- | ---: | ---: |
| 首个 ID，也是首段文字 | 38.546 [38.239, 38.782] | 34.977 [34.550, 35.557] |
| 每请求 TPOT | 31.360 [31.164, 31.510] | 31.324 [31.137, 31.534] |
| 合并 ITL | 31.317 [31.176, 31.559] | 31.321 [31.122, 31.524] |
| 收到 `[DONE]` | 132.678 [132.222, 133.505] | 129.212 [127.962, 130.329] |

同一对内先算“未命中首字 − 命中首字”，再取中位数是 3.533 ms，四分位区间为 3.185～3.819 ms。24 对里有 23 对差值为正。直接减两列中位数得到 3.569 ms，两个统计量不必相等。只把 96 个输出除以各自 24 段 R2 到 `[DONE]` 的时间之和，分别是 29.948 和 30.685 token/s。没计 R1、重置和请求外空闲，不能据此报稳态服务容量。

<a id="insight"></a>
## 在 MindStudio Insight 找到同一层

1. 每个条件分别建目录，放入该条件两个完整的 `*_ascend_pt`，保留子目录及解析结果。导入父目录，在 Timeline 确认 `Card: 0-1`。不要把另一条件的同名 rank 一起导入。
2. 展开 `Ascend Hardware`，右键 `Stream 61`，选 `Pin Same-named Lane (Stream 61)`。接着给 `Stream 27` 做同样的操作。核对完整行名末尾的 rank。两张图顶部四条完整的行依次是 61/rank 0、61/rank 1、27/rank 0、27/rank 1。换作业要重新核对流的用途。
3. 搜 `FusedInferAttentionScore`。会同时找到 Host 的工作区查询，选中硬件流上的设备事件，核对 `Slice Detail` 里的输入、时长与任务号。这里 rank 0 分别是 373236 和 379927。收起搜索框，展开 rank 0 的 PyTorch 轨道。任务号只用于定位本文件的记录。
4. 用每次采样的第一轮、首个 QKV 投影、首个 FIA、`o_proj` 和 down 的形状辨认第 0 层。通信另查 `Group group_name_3 Communication`。跳过开头的 `_503_0_1`，两处分别是 `hcom_allReduce_AicpuKernel_503_1_1` 和 `_503_2_1`。两卡均为 rank_size 2，导出类型为 `BFP16`。两组每次的 count 分别是 1,052,672 和 4,096。实际链路流量还会受到算法和协议影响。

[未命中原图](../../dist/assets/insight-miss.png) · [命中原图](../../dist/assets/insight-hit.png)。原生界面可能截短行名，缩放框都显示约 1.2 ms，实际边界略有不同。截图从 Insight 窗口直接取得，原始 JPEG 本地留存，站内 PNG 只转换封装格式。没有跨 rank 时钟转换和误差证据。下图用导出事件统一比例，各自从本地首个 RmsNorm 起算，只读单卡内的先后。

![前缀命中前后，两卡的首层 Host、计算流、发起流、同步、拷贝和 TP 汇总](../../dist/assets/a5-prefix-tp2.svg)

| 第 0 层的单次记录 / μs | 未命中 r0 | 未命中 r1 | 命中 r0 | 命中 r1 |
| --- | ---: | ---: | ---: | ---: |
| QKV 投影 | 26.834 | 26.626 | 13.089 | 13.067 |
| ScatterPaKvCache | 6.236 | 6.902 | 2.926 | 3.168 |
| FusedInferAttentionScore | 22.317 | 21.680 | 16.489 | 16.478 |
| 输出投影 | 21.084 | 21.343 | 10.131 | 10.009 |
| 输出归约，汇总轨道 | 126.364 | 100.103 | 61.107 | 63.722 |
| gate/up 投影 | 92.666 | 92.816 | 42.326 | 41.829 |
| down 投影 | 55.600 | 55.556 | 25.992 | 26.218 |
| down 归约，汇总轨道 | 100.022 | 91.173 | 50.918 | 52.886 |

上表用 `kernel_details.csv` 的设备时长及归约汇总。图用 `trace_view.json`，保留每个事件的原始小数精度。`torch_to_npu` 只连本文件里的端点。`EVENT WAIT` 和 `NOTIFY WAIT` 是同步任务。Stream 27 上的 `HcclLaunchAicpuKernel` 可以与汇总重叠。两张表都不能用任务时长相加得到整轮时间。

**把所有流按一条计算流的边界切开，会发生什么？** 把 Stream 61 上四个 `_prepare_pos_seq_lens_kernel` 的起点当作边界，最后一段止于导出末尾。未命中 rank 1 在四段里分别数到 79、90、88、39 个 `HcclLaunchAicpuKernel` 起点，总数 296。按通信组里的序号看，四轮却各有 73 个 AllReduce 和 1 个 AllGather。不能用时间窗内的发起数代替本轮完成的集合通信数，也不能凭这组计数给错位归因。复算字段为 `launches_by_time_window`。

每份设备记录均有 4 次位置准备、4 次采样和 4 次状态更新。每轮 36 次 FIA、73 次 AllReduce、1 次 AllGather，序号从 0 延续至 295。第一次位置准备开始到本轮 `_post_update_kernel` 结束，未命中两卡分别为 47.417、46.830 ms，命中为 41.489、41.778 ms。这是带 profiler 的局部窗口，不能从客户端首字里扣掉它。

<a id="projection"></a>
## 静态投影的输入在哪一步量化？

[单卡脚本](projection.py)从 Qwen3-30B-A3B 的 BF16 权重取 `model.layers.0.self_attn.o_proj.weight`。每个输出通道用 `max(abs(w))/127` 做尺度，下限处理见脚本。转置后是 ND 的 INT8 `[4096,2048]`。随机种子 1219，令 `q∈[−63,63]`，1 行取 32 行的第一行。输入用 `q/64` 的 BF16 或已备好的 q，偏移和偏置为零，反量化尺度为通道尺度除以 64。直接运行安装版本的 `AscendW8A8LinearMethod.apply`。脚本构造了该方法需要的字段，没有执行整模型加载、自动格式选择、TP 或上游产出 INT8 的工作。

先确认 BF16 重新量化后逐元素等于 q，两路输出再对齐 CPU 的 INT32 点积、乘回尺度并转 BF16。2048 和 65536 个输出分别有 0 个不相等，首行也对齐。[参数摘要和逐组记录](projection.json)提供权重、输入和输出校验值。

每种组合预热 30 次。每组用 NPU Event 夹住 20 次调用，结束事件同步后换算到一次。四个组合按正、反顺序交替跑 40 组。另采 Level1 Memory，每种先预热 1 步、再采 5 步。下表均为中位数。最后一列来自矩阵乘的 `aic_main_mem_read_bw(GB/s)`，记录的是带宽字段，无法按 8 MiB 权重直接反算实际 HBM 读取次数。

| 入口 | 调用 / μs，40 组，含四分位区间 | AscendQuantV2 / μs | QuantBatchMatmulV3 / μs | AIC 读带宽 / GB/s |
| --- | ---: | ---: | ---: | ---: |
| 1 行 BF16 | 35.309 [35.051, 35.611] | 4.273 | 9.539 | 58.898 |
| 1 行 INT8 | 18.445 [18.355, 18.557] | 无 | 9.608 | 60.072 |
| 32 行 BF16 | 35.480 [35.290, 35.663] | 4.865 | 10.636 | 63.845 |
| 32 行 INT8 | 18.362 [18.284, 18.492] | 无 | 10.252 | 66.603 |

![同一份 INT8 权重的两条入口，分别取 1 行和 32 行的第 3 个采样步](../../dist/assets/a5-projection-w8a8.svg)

[32 行 BF16 原图](../../dist/assets/insight-bf16.png) · [32 行 INT8 原图](../../dist/assets/insight-int8.png)。按同一采样步核对 Host 标记和流 61。BF16 组的任务 5342 与 5343 之间有 34.800 μs 的间隔，INT8 组任务 5353 直接消费整数。单步采样中每步同步，另做的无 profiler 循环每 20 次才同步，两组数不能相减求提交开销。本实验没有回答浮点模型与量化模型的质量或吞吐差异。

<a id="stop"></a>
## 四个新 ID，几次能看到文字？

同一个服务接着跑 [8 对消息](buffer.jsonl)，每次先清缓存再跑 R1，两组 R2 都命中 256。按 AB、BA 轮换，一边省略 stop，一边指定 `stop=["#never-matches-this-output#"]` 和 `include_stop_str_in_output=false`。这 27 个字符没有出现在答案里。两边都以长度结束，4 个 ID 相同，最后拼成 `" A B A B"`。

| 计时中位数 / ms | 首条带 ID | 首条非空文字 | ID 口径 TPOT | 读到 [DONE] |
| --- | ---: | ---: | ---: | ---: |
| 不指定停止串 | 35.001 | 35.001 | 31.717 | 130.253 |
| 指定并隐藏长停止串 | 34.969 | 129.814 | 31.615 | 129.898 |

后一组 8 次都只有末条消息带文字，前三条均为空字符串。只数非空文本没有第二次刷新，算不出两个文本增量的间隔。ID 仍有 4 次到达，所以可以计算 ID 口径的 TPOT。这里保留了全部 8 对，是功能对照。没有单独采这个开关的 NPU Trace，也没有记录 API 内部首个字符就绪时刻。

<a id="permits"></a>
## C 到了，什么时候才能发出去？

重启相同配置的服务，用 [permits.py](permits.py) 每次先给 R1 预热两个块，再按 0、20、40 ms 的目标时刻交出三条相同请求。每条输入 257、命中 256，生成 5 个 ID，始终为 `[362,425,362,425,362]`。每组重建线程池，每条用独立 HTTP 连接，因此发送前的计时也包括线程调度。只改池的工作线程上限。每档 1 组检查，3 组预热，12 组关闭 profiler 的计时，最后另采 1 组双卡 Trace。计时遍历三档的六种排列两次。

![每档第一组的 3 条请求，按实际到达、发出、首字、后续文本与结束时刻绘制](../../dist/assets/a5-client-permits.svg)

从[逐次记录](permits.jsonl)复算时用纳秒原值。`ready` 是客户端准备提交任务的时刻，`sent` 是调用 HTTP 请求前，`events[0].ns` 是读到第一条带文字的 data 行，`done` 是读到 `[DONE]`。各条的 TPOT 为首末文字间隔除以 4。三档都成功返回 36/36 条。每档合并 144 个间隔取 ITL 中位数。下表的 token/s 用 180 个输出除以 12 个窗口的时长总和，窗口从本组 A 到达至本组最后一条流结束。每次重置、预热及组间空闲均排除。

| 允许同时在途 | C 等发送中位数 / ms | C 发出后等首字 / ms | C 到达后等首字 / ms | ITL / ms | 每组耗时中位数 / ms | 窗口内 token/s | 首字达标 | 两项达标 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 276.141 | 34.398 | 311.109 | 30.784 | 475.996 | 31.434 | 12/36 | 0/36 |
| 2 | 131.130 | 93.488 | 224.618 | 31.101 | 392.367 | 38.241 | 24/36 | 0/36 |
| 3 | 0.105 | 98.614 | 98.734 | 34.867 | 273.864 | 54.446 | 33/36 | 0/36 |

首字达标指从各自到达算起 ≤100 ms。两项达标还要求 TPOT ≤30 ms。上限从 1 放到 3，C 在客户端的等待减少，发出后的等待反而增加。每项单独取中位数。服务没有持续接收新请求，不能用这张表给出稳态到达率。

**再查本轮一共几行。** [双卡逐轮记录](permits-trace.json)在每份 Trace 里按位置准备和状态更新分轮次，两卡的首尾 collective 序号、36 层 Q 行数和采样都核对。每行都对应本批一次新位置，TP 两卡没有把行数翻倍。三个请求合计 15 行，各档分别是 15 个 1，`1、1、2、2、2、1、1、1、1、1、1、1` 和 `1、1、3、3、3、2、2`。这是开 profiler 的另外三组，不能替无 profiler 的某一条请求指定执行轮号。这里只对照了批行数，未采 Scheduler 内部逐请求行映射。

<a id="reproduce"></a>
## 在本地复算，或在匹配设备上重跑

公开数据只含这组构造输入的字段、选定的算子与计时。下载完整仓库后，在本目录运行下面两条命令。第一条先核对运行文件和四张 Insight 截图的 SHA-256，再复算表中数据。第二条重建三张 SVG。两者都只依赖 Python 标准库。

```sh
python3 verify.py
python3 render.py
```

在匹配环境重跑时，先独占相应设备。在原实验中，由 MindIE coordinator 分配设备，隔离容器只映射所租用的卡，容器内编号从 0 开始。模型目录只读，服务只监听容器内回环地址，使用开发接口重置缓存和开关 profiler。两种服务分两次启动，单卡投影独立运行。容器限制为 20 CPU、96 GiB 内存和 8 GiB 共享内存。没有连接其他服务器的推理服务。

```sh
# 在可见两卡的隔离实验环境中，当前目录可写
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=127.0.0.1 PYTHONUNBUFFERED=1
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash serve.sh svc02
sed 's/python3 client.py/python3 permits.py/' serve.sh > permits.sh
bash permits.sh permits01

# 保留原始目录。原环境的 daemon worker 不能就地解析，用同一镜像离线解析副本
cp -a svc02 parse02
cp -a permits01 parsep
python3 -c 'from torch_npu.profiler.profiler import analyse; from pathlib import Path; analyse(str(Path("parse02/profiles").resolve()))'
python3 -c 'from torch_npu.profiler.profiler import analyse; from pathlib import Path; analyse(str(Path("parsep/profiles").resolve()))'

# 单卡实验使用同一软件组合，选择单卡环境的逻辑设备 0
ASCEND_RT_VISIBLE_DEVICES=0 python3 projection.py /models/Qwen3-30B-A3B quant02

# 提取时用新文件。脚本按本次事件名、通信组、形状和流号做断言
python3 extract.py parse02/profiles quant02/profiles > new-events.json
python3 permits_trace.py parsep/profiles > new-permits-trace.json
```

`serve.sh` 对应的模型放在 `/models/Qwen3-8B`。重新运行时用空的输出目录名。不同构建、分组或流号下若断言不适用，应先查导出的实际 ABI，不能把别的流强行当作本实验的 61 或 27。`verify.py` 针对本次公开样本做一致性检查，不读取新生成的临时文件。`render.py` 从本次发布的数据重建站内图源。

### 解析与采集限制

服务使用 vLLM 的 `/start_profile` 和 `/stop_profile`，CPU 与 NPU 同采，Level1、Pipe Utilization、无栈。Host 的 `record_shapes` 关闭，表中的形状取自设备 `kernel_details.csv`。停止时有 RECORD 状态可能截尾的提示，worker 还提示 daemon 进程不能就地解析。两次服务数据均另起进程离线解析。只报告已核对起止、算子和通信序号的样本，不保证全部异步尾部或 flow 都已导出。单卡实验另外使用 torch_npu.profiler 的 Level1、Memory、record_shapes。每组采样 5 步。

在本机把各条件的数据单独交给 [MindIE Agent](https://github.com/mindie-agent/mindie-agent) 的 profiler 复核。下面用前缀组示例。客户端并发组同样按每档两份 rank 目录单独导入。MindIE 识别的主干层数都是 36，前缀两组各 4 次前向，三档并发分别 15、12、7 次。它的汇总不能代替逐任务和客户端记录。

```sh
for arm in miss hit; do
  mkdir -p "insight/$arm"
  cp -R parse02/profiles/"${arm}"_rank*_ascend_pt "insight/$arm/"
  mindie profiler analyze --root "insight/$arm" --full-range --source csv \
    --mode inference --framework vllm --phase prefill-decode --tp 2 \
    --graph-mode eager --clock-domain per-rank --hash --output "$arm.json"
done
```

[校验清单](manifest.json)保存镜像 ID、镜像内两份仓库的 HEAD、静态量化方法文件及 Qwen3-8B 配置、索引和分词器的 SHA-256。未逐个校验 8B 权重分片。`svc02.tgz` 和 `permits01.tgz` 为两次服务原始目录，`parse02.tgz` 和 `parsep.tgz` 为对应离线解析副本，`quant02.tgz` 为单卡采集。完整 Trace 存于本地实验归档。每份截取数据另记来源 CSV 或 JSON 的哈希。前缀、并发、投影用不同的窗口，不能把它们拼成一个请求。

### 六项交付检查

| 检查项 | 本次范围 |
| --- | --- |
| 固定条件 | 两次 TP2 服务配置相同，分别比较缓存状态和客户端名额。投影固定量化权重，在相同行数下比较入口。停止串单独对照。 |
| 正确性 | 逐请求核对命中、输出 ID 和文本，投影核对整数激活、两路输出与 CPU 参考。 |
| 关闭 profiler 重复测量 | 前缀 24 对、客户端每档 12 组、停止串 8 对、投影每种 40 组。到达率上限未测。 |
| 开启 profiler 前后采样 | 前缀 4 份、并发 6 份、投影 4 份。服务告警见上文。停止串只记录 HTTP，不做设备归因。 |
| 时间线 | 前缀有两卡原图和同尺度分面，投影有两张 32 行原图和四组同尺度图。并发图是客户端时间线，另附设备轮次。 |
| 对照结论 | 只解释这组输入下的首字、每层算子、输出缓冲和客户端等待。没有校准跨卡时钟，没有跨主机结果，没有量化整模型、投机或 PP 加速结论。 |

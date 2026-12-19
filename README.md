# LLM 推理调度与执行 Wiki

[打开 Wiki](https://tflowers-0129.github.io/inference-wiki/) · [按问题选章节](https://tflowers-0129.github.io/inference-wiki/#downloads) · [查看部署](https://github.com/Tflowers-0129/inference-wiki/actions/workflows/pages.yml)

## 从哪儿开始

如果你用过聊天模型，想知道它收到请求后做了什么，可以先从[混部播放器](https://tflowers-0129.github.io/inference-wiki/#scheduler)算两轮。看看两条请求继续生成时，另一条长输入能处理多少。再跟着[一次前向](https://tflowers-0129.github.io/inference-wiki/execution.html)看模型怎样执行这一轮，走进[模型的一层](https://tflowers-0129.github.io/inference-wiki/model-layers.html)看 Attention 读历史与 FFN 选权重。接着到[第四章的 KV Cache 实验室](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-cache-lab)算两条请求共用一页能省多少空间，最后用[投机解码播放器](https://tflowers-0129.github.io/inference-wiki/speculation.html#spec-player)验证一轮可以确认几个输出。正文里的「试一试」可以先自己算，再展开答案。

第一次读可以先[跟一条请求算三次输出](https://tflowers-0129.github.io/inference-wiki/index.html#first-three)，再[交换 A、B 的批内位置](https://tflowers-0129.github.io/inference-wiki/execution.html#batch-rows)，看请求怎样找回自己的 KV。进到模型层，试着[只改一行 V](https://tflowers-0129.github.io/inference-wiki/model-layers.html#layer-mix)。继续追地址时，可以[看 DCP 把每个 Token 的 KV 写到哪张卡](https://tflowers-0129.github.io/inference-wiki/context-parallel.html#cp-slots)，或者[从 32 位整数中读出 4 位权重](https://tflowers-0129.github.io/inference-wiki/quantization.html#quant-unpack)。最后[跟踪一个 ID 何时出现在客户端](https://tflowers-0129.github.io/inference-wiki/sampling-output.html#sampling-stream)。

直接从第七章开始时，可以先展开[一条请求经过哪些步骤，每一步做了什么？](https://tflowers-0129.github.io/inference-wiki/load-balancing.html#request-route)。如果想专门弄清采样，先在[普通采样实验室](https://tflowers-0129.github.io/inference-wiki/sampling-output.html#sampling-draw-lab)保持随机数不变，看看过滤掉一个词之后输出为何会换。再到[拒绝采样实验室](https://tflowers-0129.github.io/inference-wiki/speculation.html#rejection-lab)，把同一个草稿候选分别接受和拒绝，观察校正概率怎样补足 Target 的分布。

- 想知道模型前向怎样反复提交，可以读 [图模式与异步执行](https://tflowers-0129.github.io/inference-wiki/graph-mode.html)，对照 Target、Draft 和采样的捕获边界。
- 想知道历史数据放在哪，先读 [KV Cache 的计算与容量](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html)，再看 [KV 寻址](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-decode-player)。之后可以追 [P 与 D 的交接](https://tflowers-0129.github.io/inference-wiki/pd-disaggregation.html)、[两次 SQL 补全怎样复用前缀](https://tflowers-0129.github.io/inference-wiki/kv-pooling.html#pool-walk)，或 [稀疏 Attention 怎样补回缺少的历史](https://tflowers-0129.github.io/inference-wiki/sparse-offload.html#offload-lab)。
- 想知道多张卡怎样分工，可以看 [请求与专家放置](https://tflowers-0129.github.io/inference-wiki/load-balancing.html)、[专家输入的往返](https://tflowers-0129.github.io/inference-wiki/ep-communication.html)和 [上下文怎样分片与归并](https://tflowers-0129.github.io/inference-wiki/context-parallel.html)。
- 想估算算子成本，可以先[手算一次量化点积](https://tflowers-0129.github.io/inference-wiki/quantization.html)，再看[两批 MoE 工作怎样重叠](https://tflowers-0129.github.io/inference-wiki/dbo.html)。

- 想从单卡读到整套服务，可以先看[一层怎样分到两张卡、两个阶段](https://tflowers-0129.github.io/inference-wiki/tp-pp.html)，再算[显存能留几页、每秒多少请求达标](https://tflowers-0129.github.io/inference-wiki/serving-capacity.html)。到请求返回时，沿[从 logits 到文本](https://tflowers-0129.github.io/inference-wiki/sampling-output.html)跟一次采样和停止。

网页不依赖前端框架、外部字体或脚本。克隆仓库后即可在本地预览；运行时只需要 Python 3。模型测试另需 Node.js 18 或更新版本。

<details>
<summary>章节内容、交互和实测范围</summary>

中文教学网页的首页从混部调度走到选图、稳态测试、PD 交接与抢占。混部播放器之后，用第二轮的 `SchedulerOutput` 说明 Runner 如何接到请求进度和块号，再复算一次本地前缀命中。[图执行说明](https://tflowers-0129.github.io/inference-wiki/#graph-execution)区分 Decode 比例、本轮形状和捕获档位，并注明教学配置的适用条件。

《从一轮调度到一次前向》从输入组织、算子与访存追到 metadata 同步和跨轮异步调度。《投机解码与流式指标》继续追踪候选验证、KV 有效范围和客户端收到的内容事件。章首播放器固定提议三个，默认接受前两个。本轮接受数和下一轮候选数都能从零到三单独调整，沿八个步骤展示起点、逐个提议、四行验证、提交回退与下一轮输入。状态面板随网页宽度排版，可切换完整 SVG 泳道，并配合静态完整流程图和工作坊 profiling 原图阅读。正文用同一位置的 Draft 和 Target 分布算首次拒绝与校正采样，再追到有效计数和下一 Token。实验室另比较逐 Token、成组与代理缓冲三种发送场景。网页不展示具体引擎发行编号。

十七章共用左侧篇章导航，进入后默认展开当前章的目录，点击章标题可折叠；手机通过顶栏菜单打开相同导航。

《从一轮调度到一次前向》沿 ModelRunnerV2 的输入准备、千级 Prefill 分块、KV 分页寻址、Attention、采样和下一轮输入展开。图解分别说明输入与 KV 写入位置、层内数据流、拒绝后的状态更新、Attention 计算分块、CPU／设备生成 tiling 计划的区别，以及跨轮状态更新。正文从 tiling 如何划分计算工作讲起，再说明设备长度、计划生成与多模型迁移的关系；历史输入准备微实验保留在实验档案中，不作为 V2 调用链的证据。

《一条 Token 怎样走过模型的一层》先按[六个模型系列的时间线](https://tflowers-0129.github.io/inference-wiki/model-layers.html#model-family-timeline)对照 Attention 与 MoE 的演进，再用 [Ascend 后端算子表](https://tflowers-0129.github.io/inference-wiki/model-layers.html#ascend-attention-operators)查缓存或状态、历史选择粒度、Prefill 与 Decode 的分流。后半章沿同一行复算稠密 FFN 与 MoE、DeepSeek 跨层复用、Qwen 与 GLM 的混合层、Kimi 的 Latent MoE。用 [4099 个位置](https://tflowers-0129.github.io/inference-wiki/model-layers.html#keypool-vs-lightning)对照 Lightning Indexer 与 KeyPool。Hy4-Flash 的滑窗和 IndexPool 另沿公开适配代码走读。

《KV Cache：从计算原理到系统设计》接着模型层的 SQL 算例，计算保留历史 K、V 前后的同一行输出，再数十次生成要算多少行。[KV Cache 实验室](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-cache-lab)可以换模型结构、长度、并发、相同前缀、页长、精度和 TP/DCP 分片，逐步对照已分配页、有效 KV、尾页空位、按请求计算的逻辑读量和归还时的引用数。容量按教学条件推算，实际 HBM 流量和性能需实测。

沿 ModelRunnerV2 查页池、前缀哈希、写时复制和抢占恢复，再用 [KV 寻址播放器](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-decode-player)把第九行写到页 9 的第一个位置。正文对照 BLHNC／LBHNC、GQA、MLA、稀疏索引、压缩记录及递归状态，沿 A5 的 PD 拉取记录核对每卡步幅和字节数。最后用[同一条请求比较优化](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-optimizations)，从[页不足、首字慢和长上下文的性能问题](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-diagnosis)追到具体字段与测量条件。

《图模式：捕获、回放与异步执行》接着投机篇的请求 R，切换本轮接受数，观察不同结果怎样复用同一张四行图。沿 V2 源码核对 Attention 的 Query 边界与 KV 长度、MoE 的路由与通信容量、Draft 的采样索引与块宽度。正文用 P eager、D FULL_DECODE_ONLY 复算 Ascend、H100 和 B200 的默认档位，并追踪设备流、FIA 任务更新、补齐、LM Head 容量、异步输出和 tiling 生成。已有 A5 双 rank 算子图回放测量保留原有范围与 Trace 缺口。

《负载均衡：DPLB 与 EPLB》从请求入口的 DPLB 走到单层 MoE 的 EPLB，用五张 SVG 展开 DP/EP 维度、等请求数与不同工作量、同容量专家副本放置、rank × stream 泳道和权重/映射安全切换。两个交互分别演示固定遥测下的新请求评分与等待请求估计，以及同十二个专家权重存储位置、八十次专家任务下的布局和热度变化。正文追到 DPLB 快照替换、EPLB 逻辑到物理查表与 STAIR 计数汇总。泳道是明确标注的教学构造，不使用工作坊原图推断负载均衡收益，也不把专家计数均衡度写成实际加速比。

《EP 通信与计算重叠：算子选择与融合执行》从专家任务的收发入手，比较 AllGather、AllToAll、MC2 与 MegaMoE 的通信组织和选择条件。源码算例复算 AllToAllV 的 split 数组、专家行展开和结果逆重排。跨 DP 的 FULL_DECODE_ONLY 以四个 rank 的不同 Decode 行数说明捕获集合、模式和档位协调、空 rank dummy 与整组 eager 回退。副本实验室固定四十个 token、八十次专家任务与同一专家布局，可以先改变专家所在的目标 rank，再固定同一份路由，比较按目标去重和按专家展开各有多少远端激活行、多少 BF16 数据需要传输。模拟 profiling 沿已核查的 W8A8 自定义内核，区分普通 MC2 的默认局部融合与 Fused-MC2 的 AIV / AIC flag 协作；支持单步、事件依赖和源码定位，横轴用格数表示模拟进度。A5 实操先以双 rank 同尺度事件图展示 MC2／MegaMoE 的差异，再用四张真实 Perfetto 截图对照 MC2／CANN MegaMoE 的 rank0、rank1，列出专家任务数，标明各条 flow 所属的 rank 和截图对应的采样窗口，并说明据此能得出哪些结论。

《上下文并行：KV 分片与 Attention 归并》先按 TP 与总 KV head 数的关系说明切分与复制，再以 ReduceScatter、逐行 Norm 和 AllGather 解释 SP 的激活分片，随后追踪 PCP 的 query 划分、DCP 的本地块表和有效长度。用 A5 算例对齐 Q AllGather、output/LSE 打包和归并的张量形状与通信 count。A5 实操用 DCP1／DCP2 双 rank 同尺度事件图、真实截图、同轮通信配对和逐卡任务记录对照，区分本地调用链、跨 rank 等待线索与尚未确认的原因。

《PD 分离系统：请求交接与 KV 生命周期》沿 vLLM-Ascend 与 Mooncake 源码追踪目标块分配、传输、就绪与源引用释放。用 A5 上的 129-token GQA 拉取请求复算 READ 地址和字节量，再用 TP4→TP2 的源码算例说明页内重排。逐层推送从 Proxy 先找谁讲到 D 为什么要等齐，用 V2 单测复算两轮 WRITE，并用教学算例比较等待时间和 D 的提前占页。A5 的 MQA+DCP2 记录展示逐 rank 的 HIXL 任务和 Host 完成顺序，首次预热记录了释放调用先于后台写返回。

《稀疏 KV 卸载与 HiSparse》沿完整历史、逻辑 TopK 与设备工作集讲解 Decode Offload；五张 SVG 展示地址空间、A3 泳道、A5 两段融合以及 HiSparse 页生命周期和跨层 gather。缓存实验室可切换 CPU LRU 与 Resident/Hot/Source 解析，逐步查看命中、Host miss 与 Attention 读取的物理位置，正文把同一轮索引和回填配对落到 resolver 输出张量。正文区分已合入框架、待合入算子和 RFC 方向，性能表保留作者报告及测量边界。

《KV 池化：单机混部与跨机 PD》从两台 P 机器怎样用本机 DRAM 组成同一个共享池讲起。[SQL 补全请求的 KV 池化演示](https://tflowers-0129.github.io/inference-wiki/kv-pooling.html#pool-walk)对比公共前缀的 KV 存在 P0 本机或 P1 本机时，哪一次复制需要跨机，以及 D 怎样接手第二条请求。正文把池化与 PD 交接分别对应到连接器、对象键、页表和传输地址，也给出单机混部、逐层传输与 D 本机暂存的对照。把 SQL 加长到三个完整块，可以切换编辑位置、块淘汰和本地命中，核对 P1 还要搬几块、算几个位置。[前缀块实验](https://tflowers-0129.github.io/inference-wiki/kv-pooling.html#pool-prefix)

《量化推理：位宽、尺度与算子执行》用两行激活和两个输出通道复算逐行、逐通道尺度，再用 Qwen 的输出投影和 A5 专家权重核对张量形状、权重字节数与尺度开销。[量化篇正文](content/量化推理与算子执行.md)

《微批次流水：两批 MoE 工作怎样重叠》沿四条请求追踪切片、专家路由与输出归位。固定相同的四行，把小矩阵乘从 7 格调到 10 格，可以看到两批工作同样有重叠，专家结果却可能更晚返回。[DBO 教学播放器](https://tflowers-0129.github.io/inference-wiki/dbo.html#dbo-player)

前向篇沿[普通 FIA 的 Host 长度](https://tflowers-0129.github.io/inference-wiki/execution.html#fia-host-length)追到 Attention 调用。图模式篇接着核对 [FA3 原址刷新与回放](https://tflowers-0129.github.io/inference-wiki/graph-mode.html#fa3-plan-replay)。[投机篇的 MTP 与 DSpark 算例](https://tflowers-0129.github.io/inference-wiki/speculation.html#speculation-5)沿同一次候选拒绝，对照逐步提议、整块提议和下一轮验证各自读取的行。

前向篇与投机篇统一使用 V2 的 `idx_mapping`、`num_sampled`、`num_rejected` 和 `post_update` 追踪持久状态。K=3、a=2 的算例区分有效 KV、输出与下一轮 anchor；正文说明谁需要 Host 长度回读、谁生成并使用 Device tiling 计划。Trace 排查要求关联依赖和整轮区间，不把机制图或 kernel 数量写成性能收益。

工作坊素材在格式转换、KV 启动容量和投机章真实设备时间线的对应讲解处采用三张原图。PD 播放器之后用一条实测请求对照 P/D 块表、缓存步幅和传输字节数。正文区分 P/D 实例池、本地 KV 块池和共享 KV 缓存池，以 QPS 推导配比，并分别计算 KDA 和 Lightning Indexer + DSA 的状态、缓存与交接带宽。抢占按分配失败、解除引用、重排队与重算恢复解释；播放器区分本轮执行量与轮末四类请求状态。

[素材来源清单](dist/assets/profile-sources.json) 保存源文件名、上传提交、Git blob 校验值、采用位置及重绘依据；源仓库为私有，站内图片已本地保存，阅读站点不需要源仓库权限。公开仓库和下载包只含挑选的图片与新写分析。

</details>

## 生产案例

- [KV 量化与上下文并行](https://tflowers-0129.github.io/inference-wiki/context-parallel.html#context-parallel-9) — 从 D 节点乱码查到 C8 的 KV 实际写到了哪里，另列 TurboQuant 的部署限制。
- [Target 与 Draft 的图补齐](https://tflowers-0129.github.io/inference-wiki/graph-mode.html#graph-padding-cases) — 对照 Attention 形状报错、补齐掩码和 MTP Draft 的 LM Head 容量。
- [共享专家多流与 Fused-MC2](https://tflowers-0129.github.io/inference-wiki/ep-communication.html#ep-communication-9) — 用两条流的通信次序解释死锁，再核对配置规避与 MegaMoE 的共享专家融合路径。
- [模型结构与流水线并行](https://tflowers-0129.github.io/inference-wiki/execution.html#execution-3) — 用 DeepSeek V4.1 的跨段 KV 和 Kimi DSpark 的共享 embedding 说明切层时要交接哪些状态。
- [KV 页布局](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-cache-layouts-6)、[混合页池](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-cache-layouts-10)与[递归状态复用](https://tflowers-0129.github.io/inference-wiki/kv-cache-layouts.html#kv-cache-layouts-11) — 对照高块号传输失败、长历史挤占页池以及重复请求命中归零的来源记录。

## 实操验证

[十七章实机审视](experiments/README.md#仍需独立验证的项目)逐章标出能从设备和客户端记录核对的结论，以及还缺哪组对照。[A5 双卡和单卡实验](experiments/a5-prefix-projection/README.md)从一条命中 256 个 token 的请求追到首层两次归约，附 MindStudio Insight 同名流置顶原图。另有静态 W8A8 投影、停止串缓冲和三档客户端并发的计时样本。

[实验脚本、结果与待验证清单](experiments/README.md) 保留历史 padded 输入与跨轮进度辅助函数微实验（不作为 V2 主线的执行证据），并覆盖真实 SSE 缓冲、A5 双卡 MC2／CANN MegaMoE，以及上下文并行、[PD 分离系统](experiments/pd-disaggregation/README.md)。上下文并行实验验证 PCP 布局、生产 DCP 归并与三种双卡 ModelRunnerV2 拓扑。PD 分离实验用实际 HTTP 服务、官方 proxy 和 Mooncake 完成两条交接路径。两组实验均保留原生设备截图与 Host／Device 观察边界。[DP 协调与 SP 实验](experiments/parallel-graph/README.md)保留服务器 CPU/Gloo 的数值检查，另以 A5 HCCL/NPUGraph 验证受控档位、空 rank 和回退；标量专家 payload 与完整模型的边界分别说明。教学模拟继续保留原有标识，预训练完整模型、调度、负载均衡和稀疏 KV 的未测项目逐项列出。

机器实操按[特性前后对照的固定流程](experiments/README.md#特性前后对照的固定流程)交付配置、正确性、无 profiler 的重复性能测量、前后 Trace、timeline 与指标核对。涉及多 rank 时同时展示相关计算、通信、拷贝与同步轨道；未校准时钟的数据只能使用标明独立起点的分面图，不能从截图拼接推断跨 rank 等待。

新一轮 [SP 与 MoE 图回放对照](experiments/profiling-ab/README.md)保留 A5 双卡 SP 的 400 条、MC2 eager/replay 的 480 条无 profiler 样本，以及 12 份 Trace；多 rank SVG 展示前后计算、通信与同步，MC2 回放的 flow 导出缺口单独标明。本次 SP 小形状中分片路径更慢，正文保留这一观察及设备既有告警，避免把计算行数减少直接写成性能收益。

## 本地预览

先克隆仓库：

```sh
git clone https://github.com/Tflowers-0129/inference-wiki.git
cd inference-wiki
```

在仓库目录运行：

```sh
python3 scripts/serve.py
```

该命令会先同步正文及图源下载，再把 `dist/` 作为静态站点启动。打开 [Wiki 首页](http://127.0.0.1:4173/)，按 `Ctrl+C` 停止服务。端口被占用时：

```sh
python3 scripts/serve.py --port 4174
```

不需要安装 npm 包，也不需要启动其他项目。

## 现场演示

原有播放器与新增实验室可直接定位：

- [混部调度播放器](http://127.0.0.1:4173/#scheduler)：先逐轮走过前四轮，观察 Decode 如何占用预算、Prefill 如何切块；再切换 64 / 1024 输出，对比并发与排空过程。
- [KV Cache 实验室](http://127.0.0.1:4173/kv-cache-layouts.html#kv-cache-lab)可从“两条请求共享一页”开始，把相同前缀从 4 改为 3，再比较两张卡各自存放的行数。
- [PD 交接播放器](http://127.0.0.1:4173/#pdPlayer)：先看“正常交接”，观察 R1 正在 Decode 时 R2 可以先传完 KV；再切换“KV 传输较慢”和“D 忙且目标 KV 不足”。

从第七章开始，可以从[两个副本同时收到新请求](https://tflowers-0129.github.io/inference-wiki/load-balancing.html)、[两份 Attention 怎样归并](https://tflowers-0129.github.io/inference-wiki/context-parallel.html#cp-merge)、[PD 坏页如何恢复](https://tflowers-0129.github.io/inference-wiki/pd-disaggregation.html#pd-recovery)追状态的归属。要看时间和数值怎样变化，可以[更换量化校准样本](https://tflowers-0129.github.io/inference-wiki/quantization.html#quant-calibration)、[让第二个流水线阶段变慢](https://tflowers-0129.github.io/inference-wiki/tp-pp.html#pp-pipeline)，或[改变客户端的并发许可](https://tflowers-0129.github.io/inference-wiki/serving-capacity.html#capacity-queue)。

这些动画是教学事件和预算模型。事件间距不表示实测时间，动画不能预测目标硬件上的吞吐或时延。完整假设与待验证问题在正文及网页中。

## 修改正文、图和网页

- `content/LLM推理调度与执行.md`：完整正文，图源路径为 `../dist/assets/`。
- `content/从一轮调度到一次前向.md`、`content/模型层中的Attention与MoE.md` 从输入准备走到层内计算。
- `content/KV缓存布局与递归状态.md` 维护第四章，保留原有 `kv-cache-layouts.html` 路径和各节入口。
- `content/投机解码与流式指标.md` 讲解草稿验证与客户端指标。
- `content/图模式与异步执行.md` 追踪 CUDA 与 ACLGraph 捕获、Target 和 Draft 派发、采样与跨流等待。
- `content/负载均衡与专家并行.md`：DPLB、EPLB、rank 泳道与真实 Trace 采集口径。
- `content/EP通信与通算融合.md`：EP 通信路径、算子选择与融合执行。
- `content/上下文并行与Attention归并.md`：TP 的 KV 切分、PCP／DCP 与 Attention 结果归并。
- `content/PD分离系统与KV生命周期.md`：拉取式、逐层推送式请求交接与 KV 生命周期。
- `content/稀疏KV卸载与HiSparse.md`：Decode Offload、A3/A5 算子与社区 HiSparse 接入。
- `content/KV池化与跨机PD.md`：单机混部与跨机 PD 的 KV 池化数据流。
- `content/量化推理与算子执行.md` 讲解量化点积、尺度和线性层的算子调用。
- `content/微批次流水与DBO.md` 讲解微批次切分、专家通信与计算的依赖。
- `dist/ep-model.js`、`dist/ep-app.js`、`dist/ep.css`：专家任务、目标 rank 去重与 Dispatch 逻辑 payload 教学模型；`scripts/ep-lab.html` 为面板源片段。
- `dist/ep-timeline-model.js`、`dist/ep-timeline-app.js`、`dist/ep-timeline.css`：MC2 / Fused-MC2 的源码依赖模拟与 profiling 泳道；`scripts/ep-timeline.html` 为面板源片段。
- `dist/kv-cache-model.js` 计算各卡的行数、页数、引用与字节。`scripts/kv-cache-lab.html`、`dist/kv-cache-lab.js`、`dist/kv-cache-lab.css` 维护实验室。用 `node --test tests/kv-cache-model.test.cjs` 验证跨页、命中、分片和归还。
- `dist/kv-decode-model.js`、`dist/kv-decode-app.js`、`dist/kv-decode.css` 维护 KV 寻址播放器，面板源为 `scripts/kv-decode-player.html`。
- `dist/offload-model.js`、`dist/offload-app.js`、`dist/offload.css`：TopK 缓存和地址教学模型；`scripts/offload-lab.html` 为面板源片段。
- `dist/pool-walk.js`、`dist/pool-walk.css` 配合 `scripts/pool-walk.html` 和 `scripts/pool-prefix.html` 演示 SQL 请求的 KV 交接与连续前缀查找。
- `content/张量并行与流水线并行.md`、`content/显存预算与服务容量.md`、`content/从logits到流式文本.md` 分别维护整层并行、服务容量与采样输出。
- `scripts/pool-routing.html`、`dist/pool-routing.js` 和 `dist/pool-routing.css` 维护排队、从远端取回、从头计算三种路径的对照。
- `dist/dbo-player.js`、`dist/dbo-player.css` 和 `scripts/dbo-player.html` 维护整批与微批的对照泳道。
- `scripts/build-chapters.py`：用标准库渲染首页之外的受控 Markdown；修改正文后运行同步命令即可更新网页。
- `dist/spec-model.js`、`dist/spec-app.js`、`dist/spec.css`：投机验证与流式指标实验室。
- `dist/chapter.js`、`dist/chapters.css`：新篇章的目录、搜索与排版。
- `scripts/spec-player.html`：投机交互面板源片段。
- `dist/lb-model.js`、`dist/lb-app.js`、`dist/lb.css`：DPLB 请求分发与 EPLB 期望专家任务的交互模型、图形和样式；`scripts/dplb-lab.html`、`scripts/eplb-lab.html` 为面板源片段。
- `dist/assets/*.svg`：矢量图源与 favicon，可直接编辑。
- `dist/assets/profile-*.png`：格式转换、KV 启动容量与设备时间线的原始截图；`profile-sources.json` 保存来源。
- `scripts/image_assets.py`：本地图源校验、PNG/SVG 尺寸与可移植链接处理。
- `dist/index.html`、`dist/style.css`：网页讲解、布局与样式。
- `dist/model.js`、`dist/app.js`：混部调度模型与播放器。
- `dist/pd-model.js`、`dist/pd-app.js`：PD 交接模型与播放器。

修改正文或图源后运行：

```sh
python3 scripts/sync-content.py
```

真实设备事件对照图由 `python3 scripts/render-measured-moe.py` 和 `python3 scripts/render-measured-cp.py` 重建；它们读取已保存的结果 JSON，不运行设备实验。

EP 静态泳道与交互模拟共用模型。修改 `dist/ep-timeline-model.js` 后，先运行 `node scripts/render-ep-profile.cjs` 重建 `dist/assets/ep-overlap-swimlanes.svg`，再同步正文；普通正文编辑不需要这一步。

脚本默认读取本仓库的 `content/`，生成 `dist/source.md`、`dist/execution.md`、`dist/model-layers.md`、`dist/kv-cache-layouts.md`、`dist/speculation.md`、`dist/graph-mode.md`、`dist/load-balancing.md`、`dist/ep-communication.md`、`dist/context-parallel.md`、`dist/pd-disaggregation.md`、`dist/sparse-offload.md`、`dist/kv-pooling.md`、`dist/quantization.md`、`dist/dbo.md`、`dist/tp-pp.md`、`dist/serving-capacity.md`、`dist/sampling-output.md` 和 `dist/technical-wiki-source.zip`，供页面上的下载链接使用。第二章起，`scripts/chapter_labs.py` 把正文中的播放器标记对应到 HTML 片段。单篇 Markdown 和图文包在同一位置保留锚点与「在线操作」链接，离线可看正文和图，操作播放器需要联网。这些下载生成文件由 `.gitignore` 排除，部署前会重新生成。压缩包正文引用 `figures/`，解压后可直接连图阅读。也可使用 `--manuscript /绝对路径/文稿.md`，图源仍需保存在本仓库 `dist/assets/`。

同步脚本会用对应的 Markdown 重建 `execution.html`、`model-layers.html`、`speculation.html`、`graph-mode.html`、`load-balancing.html`、`ep-communication.html`、`context-parallel.html`、`pd-disaggregation.html`、`kv-cache-layouts.html`、`sparse-offload.html`、`kv-pooling.html`、`quantization.html`、`dbo.html`、`tp-pp.html`、`serving-capacity.html` 与 `sampling-output.html`。这些生成网页随仓库提交便于直接浏览，应修改 Markdown 和模板后重建；原有 `index.html` 仍按手工图文维护。渲染支持本文使用的段落、标题、平面列表、表格、代码块和 SVG / PNG 图片，不是任意 Markdown 的通用转换器。涉及模型假设时也需检查播放器。

## 检查与测试

```sh
python3 scripts/sync-content.py
python3 scripts/check-site.py
node --test tests/*.test.cjs
python3 -m unittest discover -s tests
```

模型测试覆盖 token 记账、每轮预算与序列上限，PD 交接中的 KV 就绪、传输、源引用保留和释放时序，以及 DPLB 评分/等待请求估计和 EPLB 同容量任务守恒、热度漂移，另覆盖稀疏 KV 逻辑/物理映射、LRU 保护与失效、离散驻留和重复选择去重，以及 EP 路由的任务守恒、目标 rank 去重、本地与远端副本和逻辑 payload，另检查 MC2 / Fused-MC2 的事件依赖、角色串行、局部融合与跨 rank 消费条件。流式客户端的回环检查可单独运行 `python3 -m unittest discover -s experiments/dbo-service`，覆盖空文本带 ID、同事件多个输出和中途断流。站点检查覆盖十七篇网页的资源、跨页锚点、播放器引用、十七篇下载正文和图文源包，检查教学调用链统一使用 ModelRunnerV2，核对 PNG 头部、包内图片与来源清单字节一致性，并防止具体引擎发行号与提交标识混入公开图文。

## GitHub Pages

GitHub Pages 的部署目录是 `dist/`。仓库中的工作流负责同步正文、检查站点、运行模型测试，再把静态文件部署到 Pages。需要在 GitHub 仓库的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。

工作流成功后，实际预览地址以仓库 **Actions** 和 **Settings → Pages** 显示的地址为准。资源使用相对路径，支持 GitHub Pages 的仓库子路径。线上演示时，在该地址末尾加上 `#scheduler` 或 `#pdPlayer` 即可直达播放器。

`dist/` 内的 HTML、CSS、JavaScript、SVG 和 PNG 是本站可编辑源码，应提交到仓库；正文与播放器一起维护。

## 更新线上演示

修改、检查后推送到 `main`：

```sh
python3 scripts/sync-content.py
python3 scripts/check-site.py
node --test tests/*.test.cjs
python3 -m unittest discover -s tests
git add .
git commit -m "Update inference wiki"
git push origin main
```

`Deploy Wiki to GitHub Pages` 会自动运行并更新同一个演示地址；可在 [Actions](https://github.com/Tflowers-0129/inference-wiki/actions) 查看结果。PR 只运行检查，不会覆盖线上演示。

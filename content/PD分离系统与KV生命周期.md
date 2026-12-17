# PD 分离系统：请求交接与 KV 生命周期

一篇长输入由 P 读完，回答却交给 D 写。D 怎样接上 P 刚做完的计算？P 要把这条请求的 KV 交过去，D 先腾出地方接收，再用自己的页号找到这些历史。把输入处理（Prefill）和后续生成（Decode）交给不同实例，就叫 PD 分离。

为什么不直接把输入文本转给 D？假设第 129 个 Token 出现在一句话的句末。为了接着写，D 的每一层 Attention 都要查询前文。它用当前的 Q（查询向量）跟历史的 K（键）打分，再按分数给 V（值）分配权重，合成这层需要的信息。D 只有文本、又没有命中本地缓存时，还得从头跑模型才能得到各层的 K、V。交接这些已经算过的向量，就能省下大部分重复计算。

跟请求时要同时看两条路。入口服务 Proxy 转发请求和页号等信息，告诉两端**去哪里找、往哪里放**。每端的调度器（Scheduler）分配页，实际执行计算的 Worker 再通过传输引擎搬向量。下面把同一端合作的多个 Worker 按组内编号称作 rank。以拉取实验为例，P 和 D 各有两个 rank，各自只保存一半 KV heads，所以 D 端两个 rank 都要拿齐自己那一份。

拉取式先让 P 算完，再由 D 申请空间并读取。逐层推送先让 D 申请空间，P 每算好一层就可以发送。下面从一条 129-Token 请求看起，先找它在两端各用了哪两页，再从 A5 实验里查传输了多少字节、源端何时调用页释放函数。读到 D 已经拿到页号时，可以停一下，看看接收任务究竟交给了谁。[跟一份接收任务到 Worker](#pd-recv-plan) · [切换交接成功与失败](#pd-recovery)

> A5 实验用 `MooncakeConnectorV1` 拉取，用 `MooncakeLayerwiseConnector` 逐层推送，两者均运行在 ModelRunnerV2 上。逐层推送一节还走读 `MooncakeConnectorV2` 选中的 `MooncakePushConnector`。固定源码、Mooncake 二进制来源、脚本和结果见实验材料。 [实验材料](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/pd-disaggregation)

## P/D 两端的页表与请求状态

把 KV 缓存看成一排可以按需分配的页。每页能存多少个 Token 的 KV，用 `block_size` 表示。页表（`block_table`）按请求顺序记录实际分到了哪些物理页，源码也把页叫作 block。P、D 各有自己的调度器、Worker 和页池，同一段输入在两边可以分到不同页号。

<!-- DETAILS: 本节实测请求的模型与并行配置 -->

取 A5 拉取实验的 `prompt129-repetition0`。两层 Qwen2 使用 BF16、2 个 KV heads、head_dim=64。P、D 各用 TP2，PCP、DCP 均为 1，关闭前缀缓存。每端的两个 Worker 各持有一个 KV head 的完整历史，D rank 0 从 P rank 0 取自己的 head，rank 1 同理。[实测请求和模型配置](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/pull.json)

<!-- /DETAILS -->

看这条 129-token 请求。每页容纳 128 个位置，所以两端都需要两页：第一页装满，第二页只保存第 129 个 Token 的 KV。P、D 的调度器分别分配了下面的页号，Worker 用它查找本地的 KV 页。 [两端分配记录](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/lifecycle-summary-pull.json)

| prompt 的有效位置 | 页表下标 | P 源页号 | D 目标页号 |
| --- | --- | --- | --- |
| 0～127 | 0 | 1 | 5 |
| 128 | 1 | 2 | 4 |

D 从 P 的页 `[1,2]` 读取数据，分别写入自己的页 `[5,4]`。交接后，D 的 Attention 按自己的页表和请求长度读取历史。即使两边碰巧分到相同页号，地址也要从各自 Worker 的缓存起点计算。

**试一试。** 请求位置 128 的 KV 从 P 的哪一页出发，写到 D 的哪一页、哪个页内位置？

<!-- DETAILS: 核对答案 -->

每页 128 个位置，位置 128 正好是第二页的开头，偏移为 0。因此从 P 的 2 号页读出，写到 D 的 4 号页，页内偏移仍为 0。请求内的位置没变，变的是两端各自分配的物理页号。

<!-- /DETAILS -->

如果两端 TP、CP 或页大小不同，还要确认连接器能把同一层、同一个 KV head、同一段历史放到 D 所需的位置。 [拉取式的 head 和页映射](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L3930-L4054)

KV 之外，D 还需要模型输入、采样参数、请求标识和生成进度。这些信息通过 HTTP 请求交接，KV 数据另由 Worker 传输。因此，复制完 KV 张量只是交接的一部分。 [拉取式连接器](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py) · [逐层连接器](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)

两端还要分别经过调度。P 根据自己的 Token 预算和 KV 容量决定何时开始；D 根据自己的空间和执行队列决定何时接收、何时生成。实例之间的 PD 路由，与每个实例内部的 TP 通信，是两层不同的工作。

## Proxy、连接器与 Mooncake 的职责

proxy 选择实例并转发请求。连接器根据两端的页号安排传输，处理完成通知。Mooncake Transfer Engine 负责在已注册的缓冲区之间复制 KV。

| 参与者 | 交换的信息 | 对这条请求的作用 |
| --- | --- | --- |
| Proxy 与 P/D HTTP 服务 | prompt、采样参数、请求标识、`kv_transfer_params` | 选择实例、发起两端请求、向客户端转发 D 输出 |
| 连接器 Scheduler 与 Worker，以及 Worker 侧信道 | 本地/远端页号、布局、内存描述、完成通知 | 分配、生成传输计划、把完成状态送回 Scheduler |
| Mooncake Transfer Engine | 已注册缓冲区之间的 READ / WRITE | 实际搬运 KV payload |

proxy 把交接信息送到 D，不表示 KV 已经到达。D 可以先按预计能从 P 获得的 Token 数分配空间，但 Attention 必须等 Worker 确认目标 KV 可读后才能使用。

<!-- DETAILS: 源码对照：交接字段、两种端口与同步读写接口 -->

拉取时，D 收到 P 的源页信息。推送时，P 收到 D 的目标页信息。源码里的 remote 总是相对于收到这份信息的一方而言。

| 交接信息 | 拉取式：P 返回给 D | 逐层推送式：D 返回给 P |
| --- | --- | --- |
| `remote_block_ids` | P 的源页号 | D 的目标页号 |
| `remote_engine_id`、请求标识 | 定位保留源 KV 的 P 请求 | 定位等待接收的 D 请求 |
| `remote_host`、`remote_port` | P 的连接器侧信道 | D 的连接器侧信道 |
| 交接后的工作 | D 发起 READ | P 按层发起 WRITE |

两个连接器分别构造各自的交接字段。[拉取字段构造](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py) · [推送字段构造](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)

本章 P2P 路线直接交接 P、D 的缓存，没有启动 Mooncake Store。Worker 通过 `GlobalTE` 初始化 Transfer Engine，选择 `P2PHANDSHAKE` 和 `ascend` transport。连接器用于交换信息的 `kv_port`，与 TE 对外发布的 RPC 端口不同。 [TE 初始化与注册](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py)

连接器把 Mooncake 的同步读写放进后台线程，所以引擎仍能推进其他工作。这里的“异步”是相对于 Scheduler 而言，不表示调用了 TE 的异步 API。

实际使用的 `batch_transfer_sync_read/write` 将本地缓冲、远端地址、长度和 READ/WRITE 操作交给 C++，等整个 batch 完成才返回；成功时返回 0。 [Mooncake Python/C++ bridge](https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-integration/transfer_engine/transfer_engine_py.cpp)

<!-- /DETAILS -->

## 拉取式交接

拉取式先让 P 完成 Prefill，proxy 收到源 KV 的位置后，才选择 D 并转发请求。官方 proxy 还要求 P 生成一个 Token，并等待这段非流式 HTTP 请求结束。这个 Token 是否交给客户端，下一节会单独说明。 [Proxy 请求构造与实例选择](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)

![拉取式先选 P，P 保留源页，D 分配后读取；就绪和源释放分别推进](../dist/assets/pd-pull-handoff.svg)

<!-- DETAILS: Proxy 如何构造 P 请求 -->

`build_prefill_request` 设置 `do_remote_decode=True`，将 P 请求的 `max_tokens`、`min_tokens` 都设为 1，并关闭这一段 HTTP 的流式返回。

<!-- /DETAILS -->

### P 返回元数据，源页仍被请求持有

普通 FullAttention 路径先算完 prompt。虽然 P 的本地请求已经结束，D 还没读取 KV，因此 P 必须继续保留源页。

连接器的 `request_finished` 会检查 `do_remote_decode`，并判断请求是否因达到输出长度上限而结束。存在待交接的 prompt 块时，它返回 `delay_free_blocks=True`，并记录该请求，以便接收完成通知后释放源页。

此时 HTTP 可以返回交接信息，KV 本身仍留在 P 的已注册缓存中。Scheduler 继续保留源页引用。proxy 再把 `kv_transfer_params` 附到 D 请求，其中包含 P 的请求标识和引擎标识、源页号、侧信道入口和并行布局。 [`request_finished` 与交接字段](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py) · [Scheduler 的 `_free_request`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)

如果 D 尚未选出，或因容量不足迟迟不能接收，P 的 KV 就会继续占用空间。P 算完 Prefill 到源页可供下一请求使用，中间还可能隔着一段等待；只测 Prefill 内核时间看不到这段占用。

<a id="pd-recv-plan"></a>

### D 先分配目标页，再等待接收 KV

D 调度器先问连接器 `get_num_new_matched_tokens()`，得到预计加载量和是否异步的标记，再申请目标页。沿这次 129 个位置、D 本地零命中的拉取往下看，分配完成时连接器的 `update_state_after_alloc()` 将 D 的 `[5,4]` 存进按请求 ID 索引的待接收表 `_reqs_need_recv`，并把这条请求的 `do_remote_prefill` 关掉，避免下一轮重复触发。[登记目标块](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1985-L2002)

就在这个调度轮次里，`load_kv_async=True` 让调度器先把请求标为 `WAITING_FOR_REMOTE_KVS`。此时 `num_computed_tokens` 已经可以是 129，Worker 甚至还没拿到任务。这个数记下预计能接上的位置数，等待状态挡住了这条请求的前向。调度器还可以安排别的请求。[分配后的异步等待分支](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L1284-L1347)

到构造本轮调度输出时，`_build_kv_connector_meta()` 才调用连接器的 `build_connector_meta()`，把本地块号、预计加载量以及带有 P 源块 `[1,2]` 的交接参数装入发给 Worker 的消息，随后清空待接收表。[调度器构造消息](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L1524-L1561) · [连接器打包并清表](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2003-L2027)

清空表时，两页的 KV 到 D 了吗？还不能据此开算。D Worker 的 `start_load_kv()` 再拆出这一 rank 对应的源端点和两边的页号，将它们交给接收线程。线程读完后，完成记录通过后续轮询返回。两端传多少字节、D 何时能重回调度队列，都要沿这份任务继续看。[Worker 给接收线程的字段](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L4015-L4038)

### D 怎样把两张页表变成 8 条 READ 描述符？

Worker 最后需要一组复制范围：从 P 的哪个字节地址读、写到 D 的哪个地址、复制多少字节。这种范围记录也叫传输描述符。下面沿刚才的 `[1,2] → [5,4]` 计算。

<!-- DETAILS: 源码对照：注册缓存与获取远端内存信息 -->

Worker 初始化 KV 池后，`register_kv_caches` 为每层、每个 K/V 视图记录 `data_ptr()`、单块载荷字节数和页步幅。普通 GQA 路径按底层 storage 合并注册区，同一层的 K/V 视图可以对应同一个注册区。D 第一次接触该 P Worker 时，通过侧信道发送 `GET_META_MSG`，取回 P 的视图基址、页步幅及 TE RPC 端口。D 用 RPC 端口构造 READ 的 session，再把请求级源页号与这些内存描述配对。[注册元数据](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2646-L2740) · [Worker 侧握手](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1483-L1509)

<!-- /DETAILS -->

这次采用 LBNHC，单层 K、V 各是 `[B,128,1,64]` 的视图，B 是池中页数。一个 K 页的载荷为 `128×1×64×2 = 16,384 B`，V 页也一样。

但底层按 `[K0][V0][K1][V1]…` 存放，从一个 K 页到下一个 K 页，要跨过 32,768 B。下面用 `K_P`、`K_D` 表示配对 Worker 上同一层 K 视图的起始地址，给页号乘以这个间隔，再加起始地址，就得到两条 READ 范围。 [backend 的单层形状](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/attention/attention_v1.py#L114-L124) · [packed K/V 的分配条件](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/attn_utils.py#L1529-L1568) · [K/V 视图的步幅](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/attn_utils.py#L820-L852)

| 页号配对 | P 上的远端地址 | D 上的本地地址 | READ 长度 |
| --- | --- | --- | --- |
| 1 → 5 | `K_P + 32,768` | `K_D + 163,840` | 16,384 B |
| 2 → 4 | `K_P + 65,536` | `K_D + 131,072` | 16,384 B |

V 的范围按相同方法计算，其起始地址比对应的 K 视图大 16,384 B。只有 P、D 两边的字节范围都按顺序相邻，连接器才会合并。本例 K 页之间夹着 V，D 的块顺序又是 5、4，所以每个 D rank 提交 `2 层 × 2 组件 × 2 页 = 8` 条范围，共 131,072 B。

129 个 Token 的有效 KV 只有 `129 × 2 层 × 2 组件 × 64 × 2 B = 66,048 B`。传输量更大，是因为尾页只保存一个 Token 的 KV，却传了整页，剩余 127 个位置也占字节。 [地址、长度和合并条件](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1000-L1059) · [实测范围数与字节量](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/pull.json)

<!-- DETAILS: 源码对照：READ 参数方向与多来源接收 -->

这次 `batch_transfer_sync_read` 由 D 发起。它把上表的 D 地址传入 local buffer 列表（源码的 `src_list`），P 地址传入远端列表（`dst_list`），数据流向为 P→D。如果 D 需要从多个 P Worker 读取数据才能填满一个目标页，计算地址时还要加上各来源对应的页内偏移。D 的本地接收任务全部完成后，再按需要重排。[读描述符与分片偏移](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1000-L1059) · [接收后的重排](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L734-L787)

<!-- /DETAILS -->

### P 和 D 的 TP 不同时，谁来拼回各个 KV head？

D 需要的 KV heads 可能分散在多个 P Worker 上。D 要先收齐这些数据，再按 Attention 读取各 head 的顺序重排目标页。下面按源码推算两端 TP 不同的情况，A5 实验中两端均为 TP2。

<!-- DETAILS: 源码算例：P TP4、D TP2 的 head 合并与页内重排 -->

假设模型共有 4 个 KV head，P 用 TP4，D 用 TP2，两端都不切分上下文或模型层。缓存采用普通 NHD 布局和 BF16，每页容纳 128 个位置，每个 head 的维度为 64。P 的每个 rank 保存一个 KV head，D 的每个 rank 需要两个，因此 `tp_num_need_pulls=2/1=2`。连接器从同一 PP stage 的 P rank 列表中每次取相邻两项为一组，D rank 0 从 P rank 0、1 取 heads 0、1，D rank 1 从 P rank 2、3 取 heads 2、3。[每页来源数与 P rank 选择](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L4055-L4068) · [rank 分组](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L4131-L4190)

D rank 0 的一个 K 页有 32 KiB。P rank 0、1 的 K 页各有 16 KiB，READ 分别写到 D 的 K 页起点和起点后 16 KiB，V 同理。两次 READ 完成后，每段连续保存同一个 P rank 的 128 行，D 的页内顺序是 `[来源,位置,来源内 head,通道]`。D 的 NHD 读法需要同一位置的两个 head 相邻。以位置 0 的 head 1 为例，复制后它在 K 页内的偏移为 16,384 B，重排后为 128 B。连接器等本地拉取任务全部结束，再按块交换来源轴和位置轴。融合算子可用时直接重排所选块，另一条路径先用 gather 将数据收集到临时缓冲区，交换两个轴后再用 scatter 写回原位置。重排成功后，连接器才报告本地接收完成。如果重排报错，则按接收失败处理。[目标区段计算](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1008-L1035) · [等待与重排](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L743-L777) · [重排分派](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1149-L1181) · [gather 与 scatter](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1375-L1461)

<!-- /DETAILS -->

### D 的接收完成与 P 的源页释放

一张卡读完时，另一张可能还在传输。本次 D 有两个 Worker，执行器要收到两者发来的 `finished_recving` 完成通知，才会通知 Scheduler。Scheduler 将请求加入 `finished_recving_kv_req_ids`，再处理等待队列。

即使本轮没有模型前向，ModelRunnerV2 也能提交连接器任务并检查任务是否完成。 [ModelRunnerV2 的 `no_forward`](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/kv_connector.py#L130-L167) · [多 rank 聚合](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/distributed/kv_transfer/kv_connector/utils.py#L63-L130) · [Scheduler 的完成状态](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3175-L3236)

每个 D Worker 还向对应 P Worker 发 DONE，通知它读取已结束。P 汇总本端各 Worker 上报的 `finished_sending`，再由 Scheduler 调用 `_free_blocks`。

把这条 129-token 请求在同一主机上的记录按先后排开。下表以该请求最早的关联调用为零点，时间取自主机插桩，单位是毫秒。每个 D rank 分别接收一个 KV head。[接收任务与 DONE](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L734-L787) · [原始汇总中的 prompt129-repetition0](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/lifecycle-summary-pull.json)

| 该请求的相对时间 | 谁完成了什么 | 此刻还缺什么 |
| --- | --- | --- |
| 24.958 ms | D rank 0 的 READ 返回成功，已有 head 0 | D rank 1 的 READ 仍在执行，整条请求继续等 |
| 26.981 ms | D rank 0 向 P rank 0 发 DONE 的调用返回 | P 还在保留这条请求的源页 |
| 33.991 ms | D rank 1 的 READ 也返回成功 | 两个 head 都已传到 D，Scheduler 还要收到汇总后的完成记录 |
| 37.226 ms | D 的等待处理返回，请求状态从 `WAITING_FOR_REMOTE_KVS` 变为 `WAITING` | 可以参加下一轮调度，末 Token 的前向和采样还在后面 |
| 37.630 ms | P 的 Scheduler 进入 `_free_blocks` | 记录只跟到释放调用，未观察下一条请求何时覆盖源地址 |

如果只盯 D rank 0，会把接收完成至少提前 `33.991 − 24.958 ≈ 9.033 ms`。这段差值是两个主机 READ 返回时刻之差。两次 READ 实际都在约 18 ms 时就已发起，其中各有多少时间花在设备传输上，要查对应的设备事件。D 回到等待队列、P 进入释放函数则由两个 Scheduler 分别推动。

## P 已经采样，D 为什么还要重算最后一个 prompt Token？

proxy 交给 D 的是原请求和 `kv_transfer_params`。P 采样的 Token 没有追加到 D 的 prompt 中，P 生成的文本也没有发给客户端。元数据中的 `last_token_id` 是否使用，要看后续调用。

有了最后一个位置的 K、V，能直接选下一个 Token 吗？还缺一步。即使在最后一层，写完 K、V 也还要用 Q 做 Attention，算完这一层后续的运算，才能拿到交给输出头的隐藏状态。输出头再给词表里的每个候选打分，得到 logits。这次交接给了 D 各层的 K、V，却没交给它这行 logits。因此 D 保留前 128 个位置的历史，把位置 128 的原始输入再算一遍。

看 D 调度器下一次检查这条请求时走的 `_handle_blocked_waiting_request()`。只要请求 ID 还没进 `finished_recving_kv_req_ids`，本轮就跳过这条请求。收到接收成功的通知后，它调用 `_update_waiting_for_remote_kv()`。在本章普通 FullAttention、未被抢占的路径里，`num_computed_tokens == num_tokens` 才触发减一，然后请求恢复成 `WAITING`。若只接上前 128 个位置，原本就还剩一个输入待算，无需再退一位。需要重放滑动窗口的模型另有分支。[Proxy 的交接处理](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) · [检查完成集合、重算和恢复调度](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3155-L3190)

129-token 实测中，D 从 `WAITING_FOR_REMOTE_KVS` 回到 `WAITING` 时，计算进度从 129 退到 128。下一轮，D 以 prompt 位置 128 的 Token 为输入，将该位置的 KV 写到页号 4、页内偏移 0。页号 4 是 D 页表的第二项。每页放 128 个位置，所以从页 0 开始数，写入位置的编号（slot）是 `4×128+0=512`。Runner 把这个编号记在 `slot_mapping` 里。前 128 个位置的历史从页 5 读取。

这条请求实际返回的四个 Token ID 是 `[147,220,220,220]`。第一个 147 是 D 用位置 128 的隐藏状态经过输出头取得 logits，再按本次贪心采样选出的。此时 D 已为位置 129 选定 147，有效 KV 只算到位置 128。下一轮 D 输入 147，才把位置 129 的 KV 写到页 4 的偏移 1，对应的 slot 是 `4×128+1=513`，并从这一轮的 logits 选出第二个输出 220。这里的物理页号和 slot 都是根据页表推算的。实测请求设置了 `stream=false`，客户端在一次响应中收到这四个 ID。记录可以核对首个输出的内容，没有单独的首个流式事件到达时刻。[请求参数](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/run_pd_lab.py#L169-L181) · [该请求的实际输出](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/pull.json) · [恢复调度的实测记录](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/lifecycle-summary-pull.json) · [Runner 的 slot mapping](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/ops/triton/v2/block_table/compute_slot_mappings.py#L79-L113)

Mamba 或压缩状态不一定能靠重写最后一个 KV 位置恢复，还有 P 端截断 prompt 等额外处理。本节普通 GQA 算例不包含这些路径。

## 逐层推送式交接

同一条请求，为什么 Pull 的 Proxy 先找 P，Push 却先找 D？Pull 由 D 发起读取，先要拿到 P 的源页号。Push 由 P 发起写入，先要拿到 D 的目标页号。逐层 Push 的 Proxy 先让 D 分配目标页，收到 D 回传的信息后，再把原始 prompt 和目标信息一起发给 P。某层的 KV 一就绪，P 就可以安排把它从自己的 NPU 缓存写入 D 的 NPU 缓存，这就是这里的 D2D。 [Proxy 选择 D](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py#L491-L509) · [Proxy 转发给 P](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py#L672-L704)

![逐层推送先让 D 分配目标页，再派发 P，按层写入后收齐 DONE](../dist/assets/pd-layerwise-handoff.svg)

### P 拿到 D 的页号，怎样找到写入地址？

D 申请好页后，把目标页号、页大小、并行配置和已命中的前缀长度送回 proxy。P 根据命中前缀确定从哪里开始发送。如果一个 API 请求展开为多个子请求，proxy 要收齐各自的目标信息后才派发 Prefill。

D 请求带 `do_remote_prefill=True` 和 MetaServer 地址。分配后的 `update_state_after_alloc` 将目标页号写入 `remote_block_ids`，将命中前缀记为 `remote_cached_tokens`，proxy 再把这份 metadata 附到 P 请求。 [目标元数据与发送起点](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L1290-L1360)

MetaServer 只是 proxy 接收交接信息的接口，不搬 KV，也不是 Mooncake Store 的对象目录。真正传输前，P Worker 仍要直接取得 D Worker 的内存描述和 TE 入口。

proxy 中 `release_prefiller_kv` 等函数只是调整入口评分计数，不能据名字判断 NPU 缓存页已释放。 [目标分配与 `_access_metaserver`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)

### 层内 KV 写入事件与发送队列

发送必须等对应层的 KV 写完。P Scheduler 先按本轮计划生成发送 metadata，ModelRunnerV2 在前向前绑定它并准备逐层状态。Attention 写完一层 KV 后，Ascend hook 在计算流记录事件；`save_kv_layer` 再把事件、层标识和页映射加入后台发送队列。

后台线程等待该层的写入事件完成，再调用 `batch_transfer_sync_write`。主计算流可以继续运行该层余下算子或后续层，所以两者有机会重叠。

某些 Attention 路径没有及早记录写入事件，连接器会在较晚位置补记。发送就要等到那个位置，可用于重叠的时间也会改变。 [KV 写入通知](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/utils.py) · [逐层发送与写入事件](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)

分块 Prefill 还要考虑尾页是否写完。非最终 chunk 只发送已覆盖的完整页，最后一个 chunk 才能包含未满尾页。Scheduler 用 `local_computed_tokens` 和 `local_transferred_tokens` 确定本次要发送的范围。后一个字段记录计划传输的进度，远端是否写完还要看完成通知。

### 第一层 KV 已写入，D 在等什么？

D 要等自己需要的各来源都发完，才能报告接收完成。它不会因为第一层已到就开始 Decode。

<!-- DETAILS: 源码对照：DONE 的来源计数与多 Worker 完成 -->

发送线程处理完本来源的最终层和最终 chunk 后，向对应 D Worker 发送 DONE。消息带外部请求 ID、该接收者预期的来源数 `trans_count` 和发送者侧信道地址。D 的接收线程按请求将来源地址加入集合，达到 `trans_count` 后生成本地完成记录。Worker 再把外部请求 ID 映射回引擎内部 ID，报告 `finished_recving`。A5 的 MQA+DCP2 推送中，每个 D Worker 的 `trans_count=1`。执行器仍需收齐两个 D Worker 的完成通知，Scheduler 才能推进整条请求。[消息处理与来源计数](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L884-L947) · [实测 DONE 与完成通知](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/lifecycle-summary-push.json)

<!-- /DETAILS -->

D 的 Scheduler 在 `WAITING_FOR_REMOTE_KVS` 等待请求级的接收完成记录。两套逐层 Push 的 `wait_for_layer_load()` 都是空实现。收到所需的 KV 后，D 才按前一节的普通 FullAttention 路径，重算 prompt 末 Token 并采样首个输出。 [Scheduler 放行条件](https://github.com/vllm-project/vllm/blob/c410543d9/vllm/v1/core/sched/scheduler.py#L3599-L3630) · [实验用连接器的逐层等待接口](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L2634-L2635) · [V2 接口](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L215-L221)

如果想让 D 边收边算，先把模型缩到两层。D 从请求里就知道末 Token。第一层要等它所需的前缀 KV 到齐，然后用末 Token 算出第一层输出。第二层要等两样东西：第一层的输出，以及第二层所需的前缀 KV。等第二层也算完，D 才能用输出头和采样器选出首个新 Token。

这个方案需要 Scheduler 允许请求在整单收齐前进入前向，还需要 D 按请求、层和来源跟踪写入完成，在各层 Attention 读取前满足对应的依赖。否则 D 即使拿到了第一层的数据，也没有可用的调度入口。 [普通前向的逐层计算与末层采样](从一轮调度到一次前向.md)

### 同样叫逐层 Push，启动配置指向哪套代码？

先查 P、D 的 `kv_connector`。`MooncakeConnectorV2` 读取 `kv_connector_extra_config.use_layerwise`，为 `true` 时创建 `MooncakePushConnector`，省略或为 `false` 时创建 `MooncakePullConnector`。也可以直接写 `MooncakePushConnector`。A5 记录中的 `MooncakeLayerwiseConnector` 有独立的实现，选择逐层 Push 时两端应使用同一套。 [连接器注册表](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/__init__.py#L85-L108) · [V2 的配置分派](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/connector.py#L260-L310) · [官方配置说明](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/disaggregated_prefill.html#mooncake-v2-layerwise-push-connector)

两套 Push 都调用 Mooncake 的 `batch_transfer_sync_write()`。同样是「目标页分好了，请求还在等」，查地址、查发送队列和查 DONE 要去不同的线程。

| 要查什么 | `MooncakeLayerwiseConnector` | `MooncakePushConnector` |
| --- | --- | --- |
| P 从哪里取得 D 的内存布局？ | D Worker 的接收线程也回答布局查询 | D Scheduler 的元数据服务答复，DONE 则发给 D Worker |
| 谁执行 WRITE？ | P Worker 的专用发送线程从队列取任务 | P Worker 的发送线程池执行分层任务，`wait_for_save()` 在轮末补发并等待 |
| D Worker 怎样认定收齐？ | 按发送方地址去重，数满 `trans_count` | 核对预期的 P rank 集合及状态。没有数据要写的 P rank 也参加完成通知 |

[实验用连接器的发送队列](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L325-L337) · [接收线程](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L896-L944) · [V2 查询与通知地址](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L331-L370) · [V2 轮末等待](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L850-L895) · [V2 核对来源](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L941-L956)

<!-- DETAILS: 源码走读：8 个 Token 如何变成两次 WRITE -->

取 V2 单元测试的单 rank 用例。一个 prompt 有 8 个 Token，每轮算 4 个，恰好一轮填一页。D 的目标页 `[10,11]` 从 `remote_block_ids` 进入 P，P 的本地页 `[1,2]` 从 `build_connector_meta()` 进入 P Worker。`start_load_kv()` 装好本轮状态并启动或复用布局查询，`save_kv_layer()` 记录 NPU event 和该层的可用范围。发送线程等 event 完成再调用 Mooncake WRITE。以 MLA 为例，Attention 通过 `maybe_save_kv_layer_to_connector()` 进入这条发送路径。 [页号与本轮进度](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L94-L172) · [准备发送状态](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L266-L329) · [MLA 调用点](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/attention/mla_v1.py#L3405-L3415) · [记录事件](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L822-L848)

测试只放一个缓存视图。P、D 的基址分别是 `1000`、`10000`，每页的步幅和复制长度都是 `32 B`。`_build_layer_transfer_request()` 先配对页号，再由 `_execute_layer_transfer()` 用 `基址 + 页号 × 页步幅` 算地址。第一轮 `1 → 10`，因此是 `1032 → 10320`。第二轮只推进下一页 `2 → 11`，因此是 `1064 → 10352`。测试替换了 NPU event 和 Mooncake 写函数，断言的是调用的地址和长度。 [测试布局与模拟对象](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/tests/ut/kv_offload/mooncake_v2/test_push_sending.py#L46-L98) · [两轮 WRITE 断言](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/tests/ut/kv_offload/mooncake_v2/test_push_sending.py#L198-L261) · [页号与传输范围](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L507-L555) · [生成地址并等待 event](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L648-L676)

第一轮 WRITE 完成时，只覆盖了一半 prompt。P 对每个目的地检查所需各层的发送进度，覆盖到目标位置后才提交 DONE 任务。该任务等相关 WRITE 返回后发通知，D 再按来源确认。因此有三个可分别记录的时点：这一页写完、这一来源发完、D 的请求恢复调度。 [范围检查和 DONE 依赖](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L781-L819)

<!-- /DETAILS -->

### D 都要等所有层传完，Push 省下的是哪段时间？

用一条两层的请求算一遍。假设 P 前向用 100 ms，前后两层各算 50 ms。两层 KV 各搬 20 ms，共用一条传输通道。目标页一申请就能拿到，暂时忽略控制消息、排队和其他开销。把 P 开算记为 0 ms。Push 分别在 30 ms 和 90 ms 发出两层数据。每次发出时都满足三个条件，该层 KV 已写完、发送任务已提交、通道也可用。

![两层教学算例。Pull 在 P 结束后传两层，140 ms 收齐。Push 在第 30、90 ms 开始传输，分别与计算重叠 20、10 ms，110 ms 收齐。](../dist/assets/pd-pull-push-overlap.svg)

假设 Pull 的一批读取也按层顺序搬运。100 ms 开始读，第一层读到 120 ms，第二层读到 140 ms。Push 的第一层在 30～50 ms 传完，20 ms 全落在 P 的前向内。第二层在 90～110 ms 传，只有前 10 ms 与 P 重叠。即便第一层早就到了，D 也要等到 110 ms。两次交接总共都搬了 40 ms，D 收齐的时刻相差 `140−110=30 ms`。

如果第二层直到 100 ms 才记录就绪事件呢？前一层仍能提前传，但第二层要传到 120 ms，D 收齐的时刻只比 Pull 提前 20 ms。对照 Trace 时，要同时找 KV 写入事件、后台线程真正发起传输的时间，以及最后一份完成通知。客户端 TTFT 还包括排队、D 的前向、采样和返回。

D 提前为接收 KV 预留显存页也有代价。回到图里两层分别在 30、90 ms 发出的情况，Pull 的目标页在开算前占用 `140 − 100 = 40 ms`，Push 则占用 `110 − 0 = 110 ms`。当 D 的页池紧张时，其他请求可能因为这段额外占用而排队。P 侧也可能有写入积压。V2 的层回调遇到同一 D 实例有未完成的 WRITE 时可以先攒下已就绪的层，再在后续回调或轮末提交。要判断省了多少时间，需测量传输和 P 端计算实际重叠了多久，以及 P 算完后 D 还要等多久才能开始计算。 [轮中提交条件](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L714-L746)

后半章的 A5 记录可以查每层 WRITE、跨 rank 字节量和完成顺序。要比较 TTFT，需要在同一模型、并行拓扑、输入和并发下重跑 Pull 与 Push，单独采集无 profiler 的重复 TTFT，再用同条件 Trace 对齐目标页分配、P 前向、最后一次传输和 D 开算。现有两组 A5 的 KV head 数与 DCP 配置不同，30 ms 只来自上面的教学假设。 [实测配置和原始记录](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/pd-disaggregation)

## 源页保留与目标页回收

一条请求结束后，通常归还的是它占用的缓存页，不是销毁整个 KV 池。池的底层内存在创建后向 TE 注册，可以服务多条请求。断开 peer、注销注册区由另外的资源清理过程负责。 [内存注册与注销](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py)

![已注册 KV 池跨请求存在，源请求引用与目标页有效性各有生命周期](../dist/assets/pd-kv-ownership.svg)

D 的目标页先分配，再接收数据，加载完成后才参与计算。沿用刚才的拉取例子，假设 rank 0 已完成而 rank 1 仍在 READ，此时客户端取消请求。D 可以结束这条请求的输出，但在途 READ 还会从 P 页 `[1,2]` 读、往 D 页 `[5,4]` 写。D 的 Scheduler 将请求标为终止，尚未收到接收完成时先保留目标页。Worker 报告 `finished_recving` 后，Scheduler 发现请求已结束，走 `_free_blocks`，省去重新调度前向这一步。如果提前把块 4 分给另一条请求，尚在途的旧 READ 就可能覆盖新请求的内容。这里按源码推演取消时序。[终止时决定是否延迟归还](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L2699-L2710) · [接收完成后的两个分支](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3214-L3235)

P 端的释放条件取决于连接器。拉取式保留源页、等待读取通知。A5 实测用的 `MooncakeLayerwiseConnector` 在请求结束时不增加这项延迟。上节走读的 `MooncakePushConnector` 则在 `wait_for_save()` 等本轮 WRITE 和终止通知都处理完，正常结束时源页可走常规回收。已交给 Worker 的请求若提前取消，连接器会继续保留源页，直到 Worker 报告 `finished_sending`。 [V2 等待条件](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py#L873-L895) · [V2 正常结束与取消](https://github.com/vllm-project/vllm-ascend/blob/913f9d79f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_scheduler.py#L200-L246)

<!-- DETAILS: 源码对照：拉取和逐层推送的释放接口 -->

| 检查点 | A5 拉取式 | A5 逐层推送式 |
| --- | --- | --- |
| P `request_finished` | 有待交接源页时返回延迟释放 | 返回不延迟释放 |
| P 怎样报告发送完成 | D 通知后，经 Worker 聚合报告 `finished_sending` | `get_finished` 的发送完成集合为空 |
| `wait_for_save` | 不能用函数名代替实际后台完成条件 | 函数体为空，没有等待发送队列 |
| 源端后续处理 | 源端完成跟踪进入 Scheduler | 连接器不额外延迟，继续走 P 请求结束及分配器 fence 路径 |

<!-- /DETAILS -->

在这份推送实现中，P 可以在后台写入全部结束前调用 `_free_blocks`。

还要区分释放调用返回、实际解除页引用，以及下一请求覆盖地址。分配器可能等待在途模型 step 后才归还页，已有的层缓冲复用事件也只保护对应路径。本次实操记录了释放调用和 WRITE 返回的先后，没有覆盖全部实际复用条件。 [连接器实现](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/distributed/kv_transfer/kv_p2p) · [分配器延后释放路径](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)

## 失败、超时与取消的清理路径

拉取失败时，D 仍发 DONE，让 P 结束这次读取的跟踪并清理源引用；失败本身另外报告。普通单缓存组路径报告无效目标页。请求级错误路径则等本地任务结束，把 `failed_recving` 随 `finished_recving` 上报。

Scheduler 根据策略决定终止还是重新计算。本次 A5 实验使用默认的 `fail`。 [拉取失败的记录条件](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L619-L649) · [Worker 怎样报告失败](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2791-L2826) · [引擎默认策略](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/config/kv_transfer.py#L88-L91)

如果把加载失败策略设为 `recompute`，D 要从头算吗？把教学请求加长到 385 个输入位置，仍用普通单缓存组、每页 128 个位置，关闭投机。D 调度器已把预计加载的 385 个位置计入计算进度，但还没确认实际加载成功，页表为 `[7,2,9,4]`，前三页各覆盖 128 个位置，最后一页只覆盖位置 384。假设该轮只在等待异步加载，未安排模型 Token，重试也没有其他本地前缀可用。[按无效块截断进度](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3275-L3323)

| Worker 交给调度器的无效物理块号 | 沿请求页表遇到的第一个无效块 | 能保留的连续前缀 | D 还要计算的输入 |
| --- | --- | --- | --- |
| 只报告块 2 | 页表下标 1，覆盖位置 128～255 | `1×128=128` 个位置 | 128～384，共 `385−128=257` 个 |
| 报告本任务的全部块 7、2、9、4 | 页表下标 0，从位置 0 开始 | 0 个位置 | 0～384，共 385 个 |

第一种情况即使块 9、4 已经写入，也越不过中间缺少的 128～255。Scheduler 把 `num_computed_tokens` 退到 128；等本地接收任务结束后保留有效前缀，再按本地预算分轮补算。第二种情况没有可保留的前缀，接收任务结束后先归还该请求先前分配的页，再重试。两行表格比较的是 Scheduler **收到什么**。在本章拉取连接器的单组分支里，只要一次传输任务抛错，Worker 会把该任务涉及的本地块号全部加入无效集合；一次包含四页的失败任务就会走第二行。多组缓存的块号可能重名，该实现改报失败请求 ID，在等待接收且允许重算时，调度器把整条请求的进度归零。这些分支来自源码走读。[任务的错误上报范围](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L638-L649) · [接收结束后处理有效前缀](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3132-L3153) · [请求级错误与重试](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3341-L3394)

<!-- PD_RECOVERY -->

**把播放器的前两个选项各走一遍。** 两次都是 D 的第二个 rank 读失败，P 都能收到两份 DONE。到第三步，D 的两次接收也都是 `2/2`，都报告四个坏块。区别从调度器处理失败时开始。

- `kv_load_failure_policy="fail"` 时，`_handle_invalid_blocks()` 返回受影响的请求 ID。`update_from_output()` 把它加入错误集合，调用 `finish_requests(..., FINISHED_ERROR)`。本例返回给引擎上层的 `new_token_ids=[]`，D 不会自动补算。
- `kv_load_failure_policy="recompute"` 时，异步加载失败的请求会被记在 `failed_recving_kv_req_ids`。本例有效前缀归零，接收任务结束后才重新申请页。每轮预算 128，四轮依次算位置 0～127、128～255、256～383、384。算完位置 384 才能给位置 385 采样。

要复核日志，可以先找出现错误的请求 ID，再查该请求走向 `FINISHED_ERROR` 还是重新调度。只看 P 的 DONE 数和 D 的完成数，这两个例子分不出来。这里限定为单缓存组、允许重算的配置。失败策略放在 `--kv-transfer-config` 的顶层，与 `kv_connector` 同级。[策略字段](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/config/kv_transfer.py#L88-L91) · [按策略处理坏块](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3356-L3436) · [输出错误与空 Token 列表](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L2304-L2326)

如果 D rank 0 先报错，rank 1 还在写，D 能立刻把目标页给别人吗？把错误粒度改成按请求 ID 上报，沿同一个 R 看两次 Worker 轮询。假设两个 Worker 都要报告各自的结果。第一次只有 rank 0 的本地任务结束，它返回 `finished_recving={R}, failed_recving={R}`。聚合器把 R 还需等待的通知数从 2 减到 1，把错误请求放进待报告集合。交给 Scheduler 的请求级完成集和失败集都还是空的。D 继续持有目标页，此刻让别的请求复用会与 rank 1 的写入冲突。

第二次 rank 1 返回 `finished_recving={R}`。还需等待的通知数从 1 减到 0，R 进入本轮的完成集合，待报告失败集与完成集的交集也是 `{R}`，于是 D 的 Scheduler 同时拿到完成和失败。若 R 仍在等待远端且策略为 `recompute`，请求级错误将进度置零，接收任务结束后先释放旧目标页，再重新申请。若客户端在两次轮询中间已经取消 R，Scheduler 会先标记结束、延迟归还目标页；等两个 Worker 都报告完成后再归还，省去重算。单组的 `invalid_block_ids` 走另一条通道，聚合器直接并入各 rank 的无效块集合。这里交集等待适用于请求级失败。[收齐 Worker 完成数](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/distributed/kv_transfer/kv_connector/utils.py#L63-L99) · [错误与完成集何时一起上报](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/distributed/kv_transfer/kv_connector/utils.py#L168-L186) · [取消时延迟归还](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L2699-L2710) · [接收取消后的清理](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L3222-L3235)

如果 D 在分配前拒绝请求，例如 prompt 加最大输出长度超过服务上限，连接器会安排空接收任务。Worker 不读 KV，但仍发 DONE，避免 P 一直保留源页。

这样看同一条请求，P 收到 DONE 可以对应三种经过。正常加载时，D 的两个 rank 都读到了各自的 head。若假设 D rank 1 拉取页 `[5,4]` 时抛错，普通单缓存组分支会把本次任务的目标块号加入 `invalid_block_ids`，随后仍通知 P 可以收尾。若 D 在分配前就拒绝它，接收任务连目标块号都没有，实际搬运量为零。P 收到的通知都在回答“还要继续从我这里读吗”。要回答“可以开始 Decode 吗”，还须在 D 对照 Worker 完成集合、错误记录和请求状态。后两种是按源码改变条件的走读，前面的 129-token 实测走的是成功分支。[失败目标块的登记](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L638-L649) · [接收任务的异常与收尾](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L734-L787) · [拒绝时构造空接收](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2051-L2066)

DONE 长时间不到时，P 的完成轮询会按 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 结束超时请求的发送跟踪，以便释放源引用。 [空接收的入队条件](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2047-L2070) · [源端超时跟踪](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L219-L259)

逐层推送实现了 FAILED 消息和目标页错误报告，但这版代码没有把失败请求加入接收完成集合，也没有完整上报请求级 `failed_recving`。对应的 Scheduler 还在等待接收结束。单凭一条 FAILED 消息，无法确定它会自动转为本地重算。

MetaServer 请求和 DONE 消息各自的重试，也不能保证整条交接在有限时间内恢复。 [逐层失败与 DONE 路径](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py)

客户端断开后，proxy 取消 HTTP task 并清理路由计数，但后台设备传输不一定立即停止，页引用也有各自的释放条件。 [Proxy 取消处理](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py)

排查时保留请求标识、两端实例、目标是否已分配、还有哪些来源未完成，以及源页和目标页引用是否已归还。HTTP task 取消、页归还分配器、TE 内存注销，不能用其中一项代替其他项。

## A5 拉取式与逐层推送实测

实验独占同一台 A5 主机上的四张健康、空闲的 NPU，先后运行两套 PD 系统。两边都是实际 HTTP 服务、官方 proxy、ModelRunnerV2 与 Mooncake 原生传输，没有用 D 本地重算代替加载成功。采集结束后已确认实验进程退出并释放设备。

两套系统各测量四次，输出 Token IDs 均与自己的本地参考一致。但两套 KV head 数和 DCP 配置不同，不能据此比较 pull 与 push 谁更快。

<!-- DETAILS: 实验配置、请求与运行方式 -->

模型是固定随机种子的两层 Qwen2：hidden=512、Q heads=8、head_dim=64、BF16。两组缓存与并行条件如下：

| 项目 | 拉取式 | 逐层推送式 |
| --- | --- | --- |
| 连接器 | `MooncakeConnectorV1` | `MooncakeLayerwiseConnector` |
| P / D 的 TP | 2 / 2 | 2 / 2 |
| P / D 的 DCP | 1 / 1 | 2 / 2 |
| KV heads | 2，按 TP 分开 | 1，按 DCP 分历史位置 |
| KV 布局 | 实际 GQA 布局 | 连续的独立 K/V 张量 |
| block size / CP interleave | 128 / 128 | 128 / 128 |

每 Worker 固定 32 MiB KV 池预算，模型长度上限 2048，本轮 Token 预算 1024，最大序列数 4，eager，关闭 prefix caching。prompt 取 129、513，各重复两轮，每次输出四个 Token。每组先在同配置 P 上运行普通本地请求作为参考，再预热并采集 PD 请求。[复现命令与结果](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/pd-disaggregation)

<!-- /DETAILS -->

与各自本地参考相比，所选 Token 的 logprob 最大绝对差分别约为 0.00766（拉取式）和 0.00789（逐层推送）。两边生成的 Token ID 一致，logprob 仍有差异。随机权重检验的是交接后能否续算，不检验预训练质量。 [拉取结果](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/pull.json) · [推送结果](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/push.json)

### 设备可见集与 K/V 布局约束

正式测量前还遇到了设备可见性和缓存布局问题。下面保留当时的对照条件，便于复现时识别相同限制。

<!-- DETAILS: 实操限制：设备可见集与逐层 K/V 布局 -->

首次拉取式把 P、D 的设备可见集分开，两个 rank 都在 TE READ 建连时超时。随后用 2 MiB 对齐缓冲区单独测试 READ 和 WRITE。固定参与传输的两张物理卡、UB 配置和 QoS，只改变各进程可见的设备。四张卡都可见时，READ、WRITE 和全缓冲区校验均通过。P、D 分别只看到自己的设备时，READ 失败。通过引擎已有的 `--device-ids` 保留四卡可见、分别绑定实例后，完整交接通过。这组对照将故障范围缩小到进程的设备可见性，HIXL 内部失败的具体原因仍待确认。

首次逐层推送采用普通 GQA/DCP1。上面拉取算例中 K/V 的页步幅为 32,768 B，单组件一页只占 16,384 B。注册时检查 `stride(0)` 与页内元素数，两者不等会进入 component transfer。这组普通 FullAttention 的 K/V 随后触发该分支的非 MLA 校验。实验改用 MQA+DCP2，分配器为 K 和 V 各开一段连续 storage，此时单组件页步幅与载荷都是 16,384 B。两端 block size 和 interleave 都设为 128，使用生产连接器的普通逐层写入路径通过。[分配分支](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/attn_utils.py#L1529-L1568) · [逐层注册的步幅检查](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L1686-L1710) · [component 路径的校验](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L1770-L1834)

<!-- /DETAILS -->

## 拉取式的多 rank READ 记录

下图分别展示同一条 513-token 请求在 D rank 0 和 rank 1 上的记录。数据由 Linux 上的 Perfetto 原生解析器读取，截图来自浏览器查看器。两张卡分别发起 READ，读取各自所需的 KV。

`AscendCL@hixlOpBatchRead` 是 CANN 调用，`HixlBatchGet` 是设备任务；按同文件的 `connection_id` 配对，再用请求记录确认归属。

![拉取式 D rank0 的真实 CANN Read 与 HixlBatchGet](../dist/assets/profile-pd-pull-d-rank0.png)

![同请求 D rank1 的真实 CANN Read 与 HixlBatchGet](../dist/assets/profile-pd-pull-d-rank1.png)

| 该次请求的接收者 | TE 范围数（5 个逻辑页） | TE 调用中的字节量 | 选中设备 Get 任务 |
| --- | --- | --- | --- |
| D rank 0 | 20 | 327,680 B | 约 47.409 μs |
| D rank 1 | 20 | 327,680 B | 约 45.766 μs |

513 个位置需要五页，第五页只保存一个 Token 的 KV，TE 仍传整页。每 rank 的字节量为 `5 页 × 2 层 × 2 份 K/V × 16,384 B = 327,680 B`。 [该请求的范围数、字节量与设备任务](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/profiling-events-pull.json)

两图各自缩放，左边缘不是同一同步时刻。Get 持续时间只属于选中的设备任务，不包含整次 TE 调用、排队或端到端交接。

选中任务的 HostToDevice flow 只有终点，所以这里按相同连接字段配对，没有补画原记录中缺失的因果箭头。

### READ 成功后，P 与 D 各自推进

下图用同一台主机的单调时钟排列了这条请求的 CPU 事件，可以比较 READ 返回、D 恢复调度和 P 调用释放函数的先后。脚本把 JSONL 中的 begin/end 记录转换为 Chrome trace，交给 Perfetto 显示。图中只含 Host 记录，所有时间戳均来自主机。

rankS 表示引擎 Scheduler，rankU 表示日志未确定 rank，均不能改称 rank 0。

![拉取式真实 Host 观察：两 rank 读取、D 就绪与 P 释放调用](../dist/assets/profile-pd-pull-host-lifecycle.png)

记录包含两个 D rank 的读取返回、完成通知和 D 状态推进，以及 P 的释放调用。它能核对调用顺序，但两端 Scheduler 各自推进，不能合成一个“交接完成”的时刻。

记录函数调用、写日志和采集事件都会引入开销。这条时间线只用于核对调用顺序，无插桩服务的时延需要单独测量。 [Host 导出脚本与生命周期结果](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/pd-disaggregation)

## 逐层推送时，各 rank 的发送量为什么不同？

DCP2 每 128 个位置轮换一个 rank。513 个位置需要五段，所以 rank 0 持有三段，rank 1 只有两段。rank 0 因而要多发一个尾页，即使尾页只写了一个 Token 的 KV。

<!-- DETAILS: 地址复算：513-token 请求的分片与页号 -->

取实测 `prompt513-repetition1`。P 页表是 `[3,2,1]`，D 是 `[1,2,3]`。MQA+DCP2 下，interleave 与页长都是 128 个位置。第 `g` 段由编号为 `g % 2` 的 rank 保存，本地页表下标为 `g // 2`。位置 512 落在全局第 4 段，只有 rank 0 写这一段的页内偏移 0，从 P 页 1 搬到 D 页 3。rank 1 用前两个表项，传输到 D 页 2 就覆盖了自己持有的全部历史。[逐 rank 的页映射](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/utils/utils.py#L179-L351) · [分配记录和实际发送列表](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/lifecycle-summary-push.json)

<!-- /DETAILS -->

下面两图分别查看同一条 513-token 请求的 P rank 0、1，聚焦最后一层。每份完整采集有四条请求、每请求两层，共八次 `HixlBatchPut`；对应 CANN 调用是 `AscendCL@hixlOpBatchWrite`。

普通 TP 的 HCCL 通信发生在同一实例的 rank 之间。跨 P/D 的 KV 写入要看 HIXL 任务。

![逐层推送 P rank0 的真实 HIXL 写入任务](../dist/assets/profile-pd-push-p-rank0.png)

![同请求 P rank1 的真实 HIXL 写入任务](../dist/assets/profile-pd-push-p-rank1.png)

| 513 Token 请求的来源 | 每层页号配对 | 每层 TE 范围数 | 每层 TE 字节量 |
| --- | --- | --- | --- |
| P rank 0 → D rank 0 | 3→1、2→2、1→3 | 6 | 98,304 B |
| P rank 1 → D rank 1 | 3→1、2→2 | 4 | 65,536 B |

每页 K、V 各生成一个范围，再按层提交 WRITE，因此 rank 0 每层六个范围，rank 1 每层四个。所有观察到的 TE 写调用均成功返回。

<!-- DETAILS: 地址与字节量复算：单层、单请求和四次测量 -->

这条连续 K/V 路径按 `视图基址 + 物理页号 × 16,384 B` 计算 WRITE 地址。本次 P 页按 3、2、1 递减，D 页按 1、2、3 递增。连接器为每页的 K 和 V 各生成一个范围，再按层提交批量 WRITE。两层合计，rank 0 传 196,608 B，rank 1 传 131,072 B。129 Token 时，两 rank 每层各传一页。四次测量合计，P rank 0 发送 524,288 B，rank 1 发送 393,216 B，所有观察到的 TE 写调用均成功返回。[WRITE 描述符](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py#L462-L514) · [逐层范围数、字节量与返回码](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/profiling-events-push.json)

<!-- /DETAILS -->

分块 Prefill 时，“最后一个 chunk”还要按来源判断。某个来源已覆盖自己的最后一页，就可以完成最后一层并发 DONE；另一个来源可能还有尾页。D 等待映射要求的必要来源，不要求所有 rank 在同一个全局 chunk 边界发送相同消息。

本次两种长度都由一次 P 调度完成，没有实测跨 chunk 场景。两张设备图也未做跨卡时钟校准，不能用作共同时间轴。

### 首次预热的释放调用与 WRITE 返回

首次用 129-token 请求预热时，P 的 `_free_blocks` / `_free_request_blocks` 先返回，约 191 ms 后最后一次 TE WRITE 才返回。下图按同一主机的单调时钟排列两个源 rank、Scheduler 和完成处理的调用记录。

![逐层推送首次预热的真实 Host 记录：P 释放调用返回早于最后写返回](../dist/assets/profile-pd-push-host-lifecycle.png)

读图时先找三个时点。第一个是释放调用返回，第二个是分配器实际把页归还给页池，第三个是另一个请求用这页写入新数据。逐层连接器没有采用拉取式 `finished_sending` 的额外保留规则，分配器仍可能延后归还。这里记录了第一个时点及 WRITE 返回。要判断是否提前覆写，还需要实际的 `block_pool.free_blocks` 和下一次写入记录。

预热输出与本地参考仍一致。随后四次测量的顺序与首次预热不同，每次都是四个 WRITE 全部返回后，P 才调用释放函数。

少量成功请求不能证明任意负载下都能安全复用源页，首次建链的长 WRITE 也不能代表稳态传输时间。 [预热观察与边界](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/pd-disaggregation/results/lifecycle-summary-push.json)

## 在 Linux 上复查 Perfetto 记录

实际采集使用 Ascend profiler 的 CPU+NPU activities。Worker 处于 daemon 进程，采集目录需在进程退出后用 `torch_npu.profiler.profiler.analyse` 离线解析；本次先得到原始采集，再生成每 rank 的 `trace_view.json`，最后由 Linux Perfetto 原生解析器打开。

```sh
trace_processor_shell --httpd --http-ip-address 127.0.0.1 \
  --http-port 9001 /private/capture/ASCEND_PROFILER_OUTPUT/trace_view.json
```

通过 SSH 将该 loopback 端口转发到本机后，在 Perfetto UI 选择已加载的 trace。拉取搜索 `HixlBatchGet`，推送搜索 `HixlBatchPut`，再用请求标识、层号、字节量和连接字段确认归属，不要直接挑最长的条形。

Host 生命周期图来自另外导出的观察记录，图注与来源清单区分这两种文件。

本次 Python TE 后台的 `record_function` 没有进入 NPU trace，但 JSONL 保留了调用记录，原生 CANN/HIXL 任务也能单独定位。导入器把部分重叠完整事件移入 overflow track，所选 HostToDevice flow 还有缺失端点。限制与原文件校验值一同保存在实验材料中。

空白、缺失函数区间或一次较长调用，都要结合其他证据，才能解释为等待、瓶颈或异常。 [查看步骤、脚本与来源](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/pd-disaggregation)

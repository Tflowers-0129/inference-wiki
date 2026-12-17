# 微批次流水：两批 MoE 工作怎样重叠

四条请求在同一轮 Decode。每条都要把一行激活送给选中的专家。如果四行一起发，专家要等这一次分发把输入送来。要是先发前两行，后两行能不能利用这段时间先做 Attention 和路由？Dual Batch Overlap（DBO）把一次前向分成两个小批，让一批的通信有机会和另一批的计算同时进行。

跟着这四行看两个时点。发起分发（Dispatch）后，另一批可以做已经准备好的计算。这一批的专家仍要等自己的输入到达，算好后再把结果送回原位（Combine）。[MoE 的 Dispatch 与 Combine](EP通信与通算融合.md) · [vLLM 的 DBO 设计](https://github.com/vllm-project/vllm/blob/5df63a72/docs/design/dbo.md#L3-L27)

一行里装的是模型刚为一个输入位置算出的那串数。**路由**会替这行选专家，还会给每位专家分一个权重。若 R2 选中本卡的 E0 和另一张卡的 E2，本卡算完 E0 只拿到了一份贡献。它还要等 E2 的贡献送回来，才能继续算 R2。等待期间，R0 若已经凑齐所需输入，就有机会先往下算。这里能换的是先做哪份已经就绪的工作，R2 仍需要原来那两份答案。

本例每张卡各有一个负责提交模型工作的进程，用 rank 指代它在并行组里的编号。每个 rank 的调度器各交来四个请求，本地的执行器（Runner）先与另一个 rank 交换信息，判断本轮能否拆批。拆成两批后，Runner 需要记住每个微批对应哪些输入行，才能让每个专家的计算结果回到正确的位置。两份最终输出按原请求顺序拼回去，采样器才知道哪一行是 R2 的。沿上游 GPU ModelRunnerV2 的 eager 路径，分批与归并集中在下面几处。

```text
GPUModelRunner.execute_model 收到 scheduler_output，DP 各 rank 协调得到 batch_desc
  batch_desc.num_ubatches > 1 → UBatchRunner.prepare(...) → 两份切片与各自的前向上下文
  UBatchRunner.run(...) → 启动微批线程，两条线程分别提交这批模型计算和专家通信
  两线程返回 → merge_ubatch_outputs(...) → 合并的隐藏状态，再由 sample_tokens 读取
```

前两步的协调需要相关 rank 交换状态。第三步的两条 Host 线程属于**同一 rank**，各自提交的 Dispatch/Combine 才跨专家并行组交换数据。若协调结果只允许一份，eager Runner 直接调用模型，就不会出现上面的两条微批线程。[拆批时才构造微批状态](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1888-L1898) · [两种 eager 前向入口](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L2027-L2044) · [启动线程和拼回返回值](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L498-L527)

## 四个 Decode 请求怎样拆成两批？

取上游 GPU ModelRunnerV2 的一轮纯 Decode。用两份数据并行（DP）副本各接一组请求，进入专家层时，两卡又按专家并行（EP）分担不同专家。固定张量并行 TP=1，每张卡独立算自己请求的 Attention。打开 DBO，使用 DeepEP 的低延迟后端；执行方式选 eager，即在本轮直接提交各项操作。两个 rank 本轮各有四个请求，每个请求只推进一个 token。下面只给其中一个 rank 的请求命名，按本轮输入行顺序排列为 R0、R1、R2、R3。另一个 rank 处理自己的四个请求。[GPU 配置示例](https://github.com/vllm-project/vllm/blob/5df63a72/docs/design/dbo.md#L30-L42) · [V2 微批入口](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1888-L1898)

调度器已经选好了本轮要跑的 token。第一章的 Chunked Prefill 把长提示分到多个调度轮次，这里的两份微批则在**同一轮前向**中处理已选好的行。

本例特意把纯 Decode 门槛调为 4（`--dbo-decode-token-threshold 4`）。该快照的默认值是 32。所有 rank 都允许拆批后，Runner 用组内最小的实际 token 数检查门槛，达到门槛就可以拆。两个 rank 都有四行，因此无须在 rank 之间补行。若一个 rank 只有三行，即使两边合计七行，本轮仍过不了门槛。[门槛默认值](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/config/parallel.py#L257-L271) · [大于等于门槛的条件](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatch_utils.py#L140-L148) · [DP 组内协调](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/dp_utils.py#L99-L138)

四行的门槛怎样落到启动参数上？在已安装 DeepEP 的上游 GPU 环境中，这个 eager 教学配置需要同时指定 `--data-parallel-size 2 --enable-expert-parallel --enable-dbo --all2all-backend deepep_low_latency --dbo-decode-token-threshold 4 --enforce-eager`。这里只列与本例有关的服务参数。组内各 rank 先交换实际行数和是否允许拆批的标志。假如其中一个 rank 自行拆成两批、另一个仍然只分发一次，各 rank 的专家通信次数就配不上。因此这项决定要在第一次 Dispatch 之前由全组协调。[上游运行条件](https://github.com/vllm-project/vllm/blob/5df63a72/docs/design/dbo.md#L30-L42) · [V2 的 DP 协调](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/dp_utils.py#L65-L85)

为什么协调代码里有一次求和，最后还能取到两卡各自的行数？看 `sync_cudagraph_and_dp_padding` 在正常跨卡协调时填的表。它有六行，列数等于 DP 组大小。这里只抽出第 0 行（真实 token 数）和第 4 行（本 rank 允许拆批的标志）。A、B 都允许拆批，分别排入 5 和 9 个位置时，A 只填自己的列，B 也只填自己的列。

```text
                           卡 A          卡 B         求和后两卡都拿到
真实 token 数              [5, 0]   +   [0, 9]   →    [5, 9]
允许拆批（1 表示允许）       [1, 0]   +   [0, 1]   →    [1, 1]
```

两张卡分别填写不同的列，按相同坐标求和（AllReduce）就保留了各自的数。先看标志有没有一列为 0，再看较小的 5 达不达到门槛。改成 B 不允许拆批，标志就成了 `[1,0]`，此时即使两边都远超门槛，也不会各自决定拆几批。[六行表的填写、交换与全员判定](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/dp_utils.py#L65-L114)

<!-- DETAILS: 如果两卡分别有 4 行和 8 行，第二批还怎么配对？ -->

仍看这条 eager 路径。输入行数较少的 rank 恰好达到门槛 4，协调后的宽度取两卡最大值 8，各 rank 都在第 4 行之后切开。8 行的 rank 两批各有 4 行真实输入。4 行的 rank 第一批有 4 行真实输入，第二批的 4 个位置全是填充。V2 会为这份切片保留一个请求条目，其有效 query 数是 0，让它以 dummy 形式参加这一轮。采样仍只选原定的有效行。若输入较少的 rank 只有 3 行，组内最小值就低于门槛，Runner 不会为了拆批而补齐。[协调后的宽度与 eager 描述符](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/dp_utils.py#L99-L150) · [全填充切片如何保持有效形状](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L46-L71)

<!-- /DETAILS -->

### 通信上下文写了 5 行，这个 rank 真能采到 5 个 ID 吗？

把同一轮纯 Decode 改成不等长，两卡分别有 5 和 9 个真实请求，仍是每请求一个位置、门槛 4、eager、无投机。两卡中较少的 5 行也已经达到拆批门槛，组内把前向宽度统一到较大值 9。切点按整数除法取 `9 // 2 = 4`，所以两份切片的宽度是 4 和 5。下面用 A0～A4、B0～B8 表示两卡各自的请求，行号各从 0 开始。[取组内最小／最大值](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/dp_utils.py#L99-L118) · [切点和末批填充](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatch_utils.py#L151-L179)

| 本轮前向切片 | 卡 A 的真实输入与填充 | 卡 B 的真实输入 | 这份通信上下文的 `num_tokens_across_dp` |
| --- | --- | --- | --- |
| 微批 0，原行 [0,4) | A0～A3 | B0～B3 | [4,4] |
| 微批 1，原行 [4,9) | A4，后面 4 个填充位 | B4～B8 | [5,5] |

![同一轮的真实行与填充行。两张卡都按 4 和 5 切微批，卡 A 的后四个填充位置不属于任何真实请求。](../dist/assets/dbo-padded-rows.svg)

跟到卡 A 的第二个微批。它自己的 `num_tokens_after_padding` 是 5，但 `num_tokens` 只数这个微批里的真实输入行，即 `min(9,5)−4=1`。A4 的全批 query 边界是 [4,5]，减掉切片起点 4，得到本地 [0,1]。另一方面，创建专家通信上下文时，源码取这份切片的宽度 5，为两卡都写 5。于是 `[5,5]` 表示两卡都按 5 行准备这个微批的通信，却不能用来统计卡 A 的真实 query，更不能当作专家各自接到的有效路由数。[未填充行数和子批字段](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L102-L174) · [每微批的通信上下文](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L402-L425)

前向结束后，卡 A 的两份隐藏状态按原顺序合并，A4 回到全批第 4 行。普通 Decode 在本例只对各自真实请求的行取 logits，卡 A 选行 0～4，卡 B 选行 0～8。两张卡的前向位置数合计 `9+9=18`，采样器实际选出 `5+9=14` 个 ID。量出设备上某一段加长或缩短时，还要回头检查每个微批各有几行有效输入，不能用 18 推算 18 个用户输出。[普通采样的有效 logits 行数](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1361-L1391) · [拼回隐藏状态](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L498-L527)

回到开头两卡各四个真实请求的例子。下图跟着其中一张卡上的 R0～R3 追踪请求行。后面的播放器也固定这四行，比较整批与拆批的通信、计算次序。[沿四行查看分发与回传](../dist/dbo.html#dbo-player)

![四个请求各有一行。前两行和后两行分别进入两批前向，按微批编号拼回四行后再采样。](../dist/assets/dbo-microbatches.svg)

四个请求的 query 起点连同结束位置是 `[0,1,2,3,4]`。Runner 在第 2 行之前切开。微批 0 取全批的行区间 `[0,2)`，微批 1 取 `[2,4)`。后者用原来的起止数组片段 `[2,3,4]` 减去 2，本批的 query 边界便成为 `[0,1,2]`。所以两批都有“本批第 0 行”，一行属于 R0，另一行属于 R2。R2 在自己序列里的 token 位置沿用原 `positions`，只在微批缓冲区中排到了第 0 行。[按 token 切片](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatch_utils.py#L176-L206) · [请求映射与位置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L163-L191) · [query 起点换算](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L202-L216)

Attention 还要知道去哪里读写历史。块表按请求取行，因此微批 1 得到 R2、R3 的块表。每个新 token 的 KV 写到缓存中的哪个位置，由一个编号 `slot` 表示。Runner 从 `slot_mappings` 中按 token 取列，切出 R2 和 R3 原定的写入位置。Runner 用切出的块表、写入位置和本批序列长度构建 Attention 元数据。这里每请求恰有一行。碰到一次调度多个 token 的 Prefill，切点还可能落在同一请求内部，此时两批各取属于自己的 query 行，前半批的可见序列长度也要截到切点。[每批 Attention 的入参](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L343-L385) · [跨过切点的请求](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L219-L238)

### 一条请求跨过切点，两批会看到相同长度的历史吗？

把纯 Decode 换成一轮含 Prefill 的教学批次。把含 Prefill 的门槛也调到 6。设两卡各有 6 行且都允许拆批，无填充。这个 rank 的调度结果按 A、P、B 列出 1、4、1 行。A、B 各处理一个 Decode 位置。P 的提示词一共 104 个位置，其中前 100 个已有 KV，这轮要写完 100～103。[门槛按批次类型选择](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatch_utils.py#L140-L148)

先看 Runner 怎么摆这 6 行。这里没有草稿，`decode_query_len=1`。`sort_batch_req_ids` 会把恰好 1 行的 A、B 排在 P 前面。于是本轮从第 0 行开始，依次是 `A、B、P100、P101、P102、P103`。每个请求占的行数累加起来，全批的 query 边界是 `[0,1,2,6]`。按 `6÷2=3`，切点落在 P100 和 P101 之间。[Runner 取执行顺序](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1289-L1299) · [排序条件](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L2435-L2447) · [按累计行数求请求切片](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatch_utils.py#L176-L206)

| 本批得到什么 | 微批 0，原行 [0,3) | 微批 1，原行 [3,6) |
| --- | --- | --- |
| 请求及本批 query | A、B 各 1 行，P 的第 1 行 | P 剩下的 3 行 |
| 本批 query 起止数组 | [0,1,2,3] | [0,3] |
| P 的原始位置 | 100 | 101、102、103 |
| P 在本批末尾的有效序列长度 | 104 − 3 = 101 | 104 |
| 若每页 4 个位置，P 的第 25 号逻辑页映射到物理页 9 | KV 写到 slot 36 | KV 写到 slot 37、38、39 |

微批 1 只包含 P。取出它原来的边界 `[2,6]`，减去微批 1 的起始行号 3，得到 `[−1,3]`。负数表示 P 比这一批早开始了一行，把它截到 0，就得到本批的 `[0,3]`。本批第 0 行对应位置 101，逻辑页号是 `101÷4` 向下取整得到的 25，页内偏移为 1。物理页 9 从 slot 36 开始，因此位置 101 的 KV 写到 `slot = 9×4+1 = 37`。[V2 的 query 边界与序列长度截断](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L202-L238) · [微批的 KV 地址切片](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L353-L385)

**这 3 行能读取哪些位置的 KV？** 两个微批共用计算流。Runner 先唤醒微批 0，按交接顺序提交工作，等微批 1 需要读取这一层位置 100 的 KV 时，微批 0 已将它写入 slot 36。因此计算 P 的序列长度时，只扣掉**本批末尾之后**还没写的行。微批 0 扣 3，微批 1 一行也不用扣。Attention 还会做因果遮挡。位置 101 可以读到 0～101，不能提前读 102、103。[共用计算流](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L458-L465) · [启动与合并](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L510-L527) · [线程交接](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatching.py#L92-L103)

**P 的两段会各采一次吗？** 在这里，每个请求只取一行来算下一个 token 的分数。看全批各请求的结束边界 `[1,2,6]`，各减 1 就得到 `logits_indices=[0,1,5]`。两批前向结果合并后，普通采样路径用这三个下标取 A、B 和 P103 的隐藏状态。P100 虽然排在微批 0 末尾，仍只是提示词中间的一行。[从 query 末尾倒推采样行](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/input_batch.py#L423-L443) · [保留全批索引](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L89-L100) · [按索引取隐藏状态](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1613-L1616)

## 一批在通信时，另一批能做什么？

以低延迟 Dispatch 为例。微批 0 已经知道 R0、R1 各找哪些专家，先把它们的激活发出去。从发出数据到专家收到可用的输入，中间有一段等待。微批 0 暂停提交工作时，负责 R2、R3 的微批 1 可以接着提交自己的计算。

<!-- DETAILS: DeepEP 在哪里交出提交机会 -->

DeepEP 发起分发后，返回接收回调和本次分发的句柄。MoE 内核把回调登记到另一微批的上下文，再调用 `dbo_yield()`。当前 Host 线程让出提交机会，另一条 Host 线程被唤醒。[DeepEP 发起 Dispatch](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L286-L322) · [登记回调并让出线程](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1210-L1247) · [Host 线程交接](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatching.py#L92-L103)

<!-- /DETAILS -->

![同一 rank 上两次切换微批的过程。微批 0 分发时，已收到输入的微批 1 可以做专家计算。微批 1 的结果开始回传后，微批 0 可以用收到的输入开始计算。](../dist/assets/dbo-overlap.svg)

图截取上游设计里相邻的两段。第一段开始前，微批 1 已经收到专家输入，所以微批 0 发起 Dispatch 后，设备能接着算微批 1 的专家 MLP。第二段开始前，微批 0 也收到了输入。此时微批 1 发起 Combine，计算侧可接着做微批 1 的共享专家以及微批 0 的专家 MLP。图中可以换批的那一刻，取决于另一批是否已有可执行的工作。[设计中的计算与通信顺序](https://github.com/vllm-project/vllm/blob/5df63a72/docs/design/dbo.md#L14-L27)

接收回调在约定的交接处运行。微批 0 恢复后取到本批的专家输入，才能计算专家 MLP。随后 Combine 把专家输出送回原 token 所在的 rank，按路由权重归并。Combine 也提供接收回调，给另一批的专家计算留下可重叠的区间。[回调归属](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatching.py#L184-L188) · [Combine 的句柄、路由与权重](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L382-L406) · [Combine 交接点](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1390-L1422)

### Host 已经换到另一批，设备上的数据也到了吗？

把主机上的两条线程和设备上的操作分开看。线程负责把接下来要执行的工作交给设备。线程 0 发起微批 0 的分发后，线程 1 可以继续提交别的工作。先前发出的设备操作可能还在进行。按这个版本的低延迟路径，分发返回的三样东西各有去处。

| 先拿到什么 | 谁在什么时候用它 | 这一刻能得出什么结论 |
| --- | --- | --- |
| `handle`，本次分发的句柄 | 微批 0 先存到 `handles[0]`。这批做 Combine 时再取出 | 结果往回送时有了与原分发配对的依据 |
| `hook`，延后提交接收工作的函数 | 线程 0 把它登记在微批 1 的上下文中。线程 1 执行到 `dbo_maybe_run_recv_hook()` 时若有待执行项，就调用它并清空 | 线程 1 可以替线程 0 提交接收操作。接收的仍是微批 0 的输入 |
| `receiver`，取出这批输入的函数 | 线程 0 恢复后执行，取回按专家排好的激活、所需尺度及每专家计数 | 微批 0 的专家算子会读取这些数据。设备还要等输入和计算资源都就绪才能开始算 |

把时序图和调用点对齐时，`dbo_yield()` 只负责让当前线程唤醒另一线程并等待。接收端若迟迟拿不到远端行，即使另一批已把可用工作做完，这一批的专家计算也得等。反过来，若远端行先到了，专家仍可能要等前一个计算让出设备资源。要区分两种情形，需把主机提交、实际接收和专家算子的执行起点一起看。[返回句柄、回调与接收函数](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L286-L338) · [异步准备与恢复后取输入](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1210-L1247) · [线程交接及回调清理](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatching.py#L92-L130) · [把回调交给下一微批](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/ubatching.py#L184-L188)

### 同一个专家收到两批输入，结果会回到哪一行？

回到最初四个 Decode 请求。设本层有四位专家，E0、E1 在卡 A，E2、E3 在卡 B。固定这个源 rank 的路由，R0 选 E0/E2，R1 选 E0/E3，R2 选 E0/E2，R3 选 E1/E2。若不切批，四位专家从这四条请求分别接到 [3,1,3,1] 行。Dispatch 拆成两次后，来自微批 0 的计数是 [2,0,1,1]，来自微批 1 的计数是 [1,1,2,0]。逐列相加仍是原来的八次专家任务。这里仅数该源 rank 的贡献。实际专家还可能收到另一 rank 的行，底层内核也可能填充工作区。

只看 R2 的一个输出分量。假设 E0 算出 2，E2 算出 6，路由权重分别是 0.25 和 0.75。在权重留给 Combine 处理的分支，这个分量应是 `0.25×2 + 0.75×6 = 5`。R0 也用了 E0/E2，却属于微批 0。低延迟分发把返回句柄存在 `handles[a2a_idx]`，其中索引是当前微批号。微批 1 的 Combine 取出自己的句柄，连同本批的专家 ID 和权重把结果写回本批输出。因此 5 会出现在这一层微批 1 的第 0 行。后续层继续变换这行的值；等模型前向拼回两批，R2 的最终隐藏状态才回到全批第 2 行。[分发返回的句柄](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L286-L322) · [回收本批句柄和权重](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py#L377-L406)

Combine 解决的是**一层之内**专家结果回到哪一行。到整个模型前向结束，Runner 还有一次按行拼接。它按微批编号保存输出，等两条线程结束，先取微批 0 的两行，再取微批 1 的两行。这样得到的 hidden states 仍按 R0、R1、R2、R3 排列。采样沿用全批的 `logits_indices`，每个原请求取回本轮应采样的行。[按微批编号合并](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L498-L527) · [按行拼接](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L263-L279) · [合并后的采样输入](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L89-L101)

**试一试。** R2 在微批 1 的第 0 行。即使微批 1 先算完，拼回全批后，R2 应该在第几行？如果按完成先后拼，会错在哪里？

<!-- DETAILS: 核对答案 -->

从 0 开始计数，R2 应该回到第 2 行。若把先算完的微批 1 放在最前面，第 0 行就成了 R2，采样时原本属于 R0 的位置会读到 R2 的结果。Runner 按微批编号拼回，保住了原来的请求顺序。

<!-- /DETAILS -->

## 怎样判断重叠带来了收益？

拆成微批后，这四行仍由各自选中的专家处理，但一次专家矩阵乘能一起处理的行数可能减少，每层还要分别为两个微批发起通信。另一批的计算如果在接收完成前就已做完，剩下的通信仍在本轮的关键路径上。比较两种配置时，可以先问两个问题。开 DBO 后，每次专家矩阵乘处理多少行？从第一批开始前向到两批输出都可采样，整个区间缩短了多少？[每微批的专家通信](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L395-L425)

### 通信和计算重叠了 7 格，为什么只省了 5 格？

先算一层的教学例子。固定 R0～R3 的路由。把时间轴划成等长的格子，每格代表一个模拟时间单位，不对应实测的毫秒数。设只有一条计算轨道和一条通信轨道，同一轨道上串行，两条轨道独立可并行。这里从分发开始计时，到专家结果全部传回为止。整批处理四行时，假设分发（Dispatch）用 8 格、专家矩阵乘（GEMM）用 12 格、回传（Combine）用 6 格。拆成两个微批后，每批的分发用 4 格、回传用 3 格，矩阵乘用 7 格。下表和播放器沿同一种满足依赖的排法走。每条轨道上的进度从第 0 格数起。

<!-- DBO_PLAYER -->

| 排法 | 通信轨道（Dispatch；Combine） | 计算轨道 | 两批全就绪 |
| --- | --- | --- | --- |
| 整批 | `[0,8)`；`[20,26)` | 四行 `[8,20)` | 第 26 格 |
| 拆批 | 微批 0 `[0,4)`、微批 1 `[4,8)`；微批 0 `[11,14)`、微批 1 `[18,21)` | 微批 0 `[4,11)`、微批 1 `[11,18)` | 第 21 格 |

拆批后，`[4,8)` 的分发和 `[11,14)` 的回传各有一段被计算覆盖，合计 7 格。GEMM 加起来却多花 `7+7−12=2` 格，所以专家段缩短 5 格。最初 4 格的分发和最后 3 格的回传都没有与计算重叠，必须计入总时间。如果每个微批的矩阵乘要 10 格，两批计算改为 `[4,14)` 和 `[14,24)`，最后一批到第 27 格才就绪。此时同样有重叠，整个专家段反而长 1 格。这个例子只验证依赖与算术。完整 DeepEP 执行顺序及整轮是否更快，需要把 Attention、共享专家、Host 交接和通信资源争用一并放回实际 Trace。

还可以反推播放器里的临界点。保持上述通信顺序，假设两个微批各用 g 格做矩阵乘，先考虑 g 至少为 4 的情况。第一批最早从第 4 格开始算。到 `4+g` 时，第二批的 Dispatch 在第 8 格已经结束，计算轨道可以直接交给第二批。第一批的 3 格 Combine 也能在第二批计算期间做完。于是最后一批结束于 `4+2g+3`。与整批 26 格打平时，g 是 9.5；若只取整数格，每批用 9 格时还有 1 格收益，10 格时会多用 1 格。这个临界点只适用于刚才指定的两条轨道和耗时。

再把播放器中**微批 1 的分发**从 4 格改成 9 格，其他用时不动。这是单独给 D1 加 5 格延迟的假设，用它找出哪里会等。先把每个微批的矩阵乘设为 7 格，走到第 11 格。G0 已完成，D1 却要到第 13 格才结束。G1 等输入，C0 等通信轨道空出来。新增的 5 格中有 3 格和 G0 一起走完，剩下 2 格没有别的计算可以同时进行，因此全部结果到第 23 格才返回，比原来的第 21 格晚了 2 格。把每个微批的矩阵乘改成 10 格，G0 本来就要算到第 14 格，D1 增加的 5 格都与 G0 重叠，全部结果仍在第 27 格返回。读 Trace 时只看到 D1 变长，还要找它结束后最早受影响的那项工作。

设备验证要让关闭和开启 DBO 的两组使用同一权重、后端、请求序列、并发和图配置。先核对输出及逐请求归属，在关闭 profiler 时重复测量吞吐、TTFT 和相邻可见文本事件的间隔。再对同条件下的一轮采集所有相关 rank 的 Host、计算、通信和同步事件，按微批配对 Dispatch、专家计算与 Combine，核对通信和计算重叠后整轮还有多少等待。跨 rank 对齐需要校准时钟。若只有独立起点，只能比较各 rank 本地的事件与依赖。[项目实操流程](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/README.md#特性前后对照的固定流程)

以上调用链取自上游 GPU ModelRunnerV2。2026-11-18 核查的 vLLM-Ascend 快照会提示忽略 `enable_dbo` 并把它重置为 False，默认 V2 模型状态也要求 `ubatch_idx == 0`。图中的四行用于复算切分与归并，本章尚无这组 GPU 配置的前后 Trace 和服务指标。[Ascend 平台配置](https://github.com/vllm-project/vllm-ascend/blob/92b6354a/vllm_ascend/platform.py#L1083-L1087) · [Ascend 的 V2 模型状态](https://github.com/vllm-project/vllm-ascend/blob/92b6354a/vllm_ascend/worker/v2/model_states/default.py#L432-L441)

<a id="dbo-client" data-section></a>
## R2 的专家结果回来，客户端还要等什么？

接着看微批 1 的 R2。即使这一层里它那个分量已经算出了 5，R2 还要经过后续层。最后一层完成后，Runner 按原请求顺序拼接两批隐藏状态。采样器取 R2 对应的行，生成它的下一个 token ID；输出处理器把 ID 解码成可发送的文本，服务才会写出这次增量。若这是 R2 已经输出了十几个 token 后的一轮，它影响的是输出中途的间隔。R2 的首字早已到达，不能拿这一轮解释它的 TTFT。[按原顺序合并两个微批](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/ubatch_utils.py#L498-L527) · [从分数到文本增量](从logits到流式文本.md)

怎样在实际的 Trace 里找到这一轮？先在两组实验里对齐请求 ID、输出位置和层，再查关闭 DBO 时是否整批分发，开启后是否真的拆成了两个微批。服务端的批次会随排队与执行速度改变，同一组外部请求在两次运行中也可能落到不同的 step。客户端可以逐请求比较，设备端应挑出路由、行数和上下文可比的轮次；如果某一组根本没有相同形状，只能分别描述设备观测。参与 rank 的时钟尚未对齐时，把两卡分面画，各自使用本地时间。

| 要回答的问题 | 从哪里开始，到哪里结束 | 需要留下什么 |
| --- | --- | --- |
| 一层专家段有没有缩短 | 该层首个相关 Dispatch → 本层最后一份所需 Combine 就绪 | 各 rank 的原始事件、微批、专家输入行数、计算／通信轨道与依赖 |
| 这一轮有无提早交付 | Runner 开始本轮 → 对应输出已可交给下游 | 还原 Attention、后续层、跨流等待、结果合并及采样的边界 |
| 用户有没有更早读到 | 同一客户端的发送 → 第一个文本事件；之后跟到最后一个文本事件 | 请求 ID、原始 token ID 数、各次文本到达、错误或超时、整场吞吐 |

项目提供一个两套配置共用的流式客户端。它用相同到达序列发送固定的 greedy 请求，逐条核对输出 ID 与文本。客户端逐个记录 SSE 输出事件的接收时间、文本增量和 token ID。若一条事件同时带三个 ID，这三个 ID 在客户端只有一个到达时刻；要知道设备分别何时完成，仍要追踪服务端的请求映射和 Trace。在无 profiler 的重复测量中比较整场吞吐和客户端时延，再用单独采集的 Trace 解释变化。可直接从实验目录取启动命令、采样边界和比较方法。目前这组 GPU 实验仍缺少两侧的正确性输出、无 profiler 性能样本及同条件多 rank Trace，7 格教学重叠不能折算成服务加速比。[DBO 服务对照与客户端](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/dbo-service) · [服务指标与达标请求数](../dist/serving-capacity.html#goodput)

# EP 通信与计算重叠：算子选择与融合执行

一个 Token 要交给两个专家。如果两个专家都在同一张卡上，发过去几份输入才够？如果专家分在两张卡，又要发几份？先跟一行输入走一趟，看看专家收到什么、结果怎么回到原处。

路由器（Router）每为一个 Token 选中一个专家，就产生一次专家任务。同一行输入要算两次，可能只需要跨卡发一次。具体要发几次，取决于两个专家分别在哪张卡上，以及通信算子能否让它们共用一份输入。AllGather、AllToAll、MC2 和 MegaMoE 是几种组织收发与计算的方式。等看懂一行输入的往返，再看输入变多或变少时怎样选用这些方式。

> 本章以 Ascend 的 EP 实现为主。通信量算例固定四个 rank、TP=1、无 PCP、八个逻辑专家且没有冗余副本，每 rank 两个专家。四十个 token 使用 top-2，产生八十次专家任务。图捕获算例与自定义 Fused-MC2 泳道分别注明自己的输入条件；这些均为教学构造，A5 实操部分另列实测。算子选择条件适用于本章核查的实现。

## Router 选出两个专家后，要发什么？

先看 rank 0 上的一行隐藏状态 `x_i`。它对应一条请求的某个位置，形状可记为 `[H]`。Router 为它选出逻辑专家 E2、E5，并给出权重 `w2、w5`。在这个例子中，E2 在 rank 1，E5 在 rank 2。

专家的 FFN 需要这一层的隐藏状态 `x_i`，也叫激活。Token ID 只是词表中的编号，不能代替这个向量。发送激活的步骤称为 Dispatch，发回并合并专家结果的步骤称为 Combine。为了正确返回，还要保留目标专家、输入来自哪一行、各段行数和路由权重等信息。它们放在哪个张量、在哪一步使用，取决于具体实现。

```text
第 i 行输入 x_i
  ├─ E2 / rank 1 → f_E2(x_i)
  └─ E5 / rank 2 → f_E5(x_i)
第 i 行输入对应的结果：y_i = w2 × f_E2(x_i) + w5 × f_E5(x_i)
```

![一行隐藏状态按 top-2 路由到专家，计算结果返回源 rank 后按原输入行加权合并](../dist/assets/ep-token-roundtrip.svg)

图中的两条专家路径不会产生两个新的输出 token。它们是同一行在一个 MoE 层里的两次专家计算。Combine 后仍要恢复这行的结果，后续层才能继续；新输出 token 则还要经过后面的模型层、输出头和采样。

一个逻辑专家若有多个副本，还要先确定本次使用哪个副本，才能知道发送目标。按专家重新排列输入时，也必须记住每行来自哪里，Combine 才能把结果放回对应的 Token 行。[通信与专家计算的调用边界](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/moe_comm_method.py) · [路由、计数与结果还原](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/token_dispatcher.py)

## AllGather 与 AllToAll 的收发路径

先取本章 TP=1 的四 rank 布局，每个 rank 初始持有十行输入。AllGather 让各 rank 获得全部四十行，再由各 rank 只计算自己持有的专家。

AllGather 负责收集输入；ReduceScatter 把各 rank 的专家贡献相加，再把每组输入对应的结果交回原 rank。没有选中本地专家的行，在本 rank 的贡献为零。

把开头的 `x_i` 放在 rank 0 的第 3 行，每个 rank 十行，拼接后它仍在全局第 3 行。rank 1 的本地第 3 行则对应全局第 13 行。合并时得让四个 rank 都对准**全局第 3 行**，否则就会把两条输入混起来。

设 `w2=0.75`、`w5=0.25`，只看输出第一列，E2 算出 10，E5 算出 2。沿这一列看四个 rank 的贡献。

| 这行到达谁 | 本地哪个专家会算它 | 归并前，全局第 3 行的第一列 |
| --- | --- | --- |
| rank 0 | E0、E1 都没被选中 | 0 |
| rank 1 | E2 | `0.75×10=7.5` |
| rank 2 | E5 | `0.25×2=0.5` |
| rank 3 | E6、E7 都没被选中 | 0 |

Reduce 这一步在对应位置加出 `0+7.5+0.5+0=8`。Scatter 再按每十行一段分结果，0～9 行归 rank 0，所以 8 回到了它的第 3 行。这里把一次 ReduceScatter 的数学效果分开讲，实际可以只调用一次集合通信。rank 0 对这行的本地贡献为零，照样需要参加通信才能拿到自己的结果。

```text
AllGather 输入与路由信息
  → 按本地专家筛选、排序和分组计算
  → 还原 token 行并形成各 rank 的贡献
  → ReduceScatter 合并结果，把结果放回本地输入对应的行
```

<!-- DETAILS: 源码对照：AllGather 的输入准备、补齐和结果收尾 -->

Ascend 的 `PrepareAndFinalizeWithAllGather` 把跨 rank 的收集和收尾放在 prepare / finalize。普通 DP 路径先按各 DP rank 中的最大行数补齐，再收集 hidden states、router logits，最后 ReduceScatter 并裁掉 padding；`TokenDispatcherWithAllGather` 内部主要做本地专家路由与还原。启用序列并行、TP 或 PCP 时，通信组与行布局还会变化，不能把这张四 rank 示意直接当成所有拓扑的调用链。[prepare / finalize 与并行组](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/prepare_finalize.py)

<!-- /DETAILS -->

AllToAll 类路径先按专家所在的 rank 整理输入，只发给需要它的目标。专家算完后，再把结果送回来源。不同 rank 之间的发送量可以不同，因此除了激活，还要知道每一段发多少行、收多少行，以及怎样恢复原来的顺序。

![全量聚合后本地筛选，与按目标 rank 组织输入及回传结果的两条数据路径](../dist/assets/ep-exchange-paths.svg)

定向交换减少了发给无关 rank 的激活，但要付出排序、统计发送量和恢复结果的成本。在这里分析的 Ascend AllToAllV 实现中，只有等分片长度从设备传到 CPU，后续通信才能开始。[AllToAllV 的预处理与回传](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/token_dispatcher.py)

因此，两条路线要同时比较传输量与重排、计数的开销。AllGather 的集合操作规整，但会让没有选中本地专家的行也到达本 rank；定向交换减少这类副本，却需要处理不规则路由。哪条更快，不能只凭通信名称下结论。

**从 rank 0 发出一行激活，怎么把计算结果放回对应的行？** 这次把第二个目标从 E5 换成 E3，让两个目标都在 rank 1。这条新输入叫 A。先在选中 AllToAllV 的每个 worker 上找到同一个入口 `MoECommMethod.fused_experts()`。这里使用 `TokenDispatcherWithAll2AllV`，下列三步在各 rank 都会执行。同一个 rank 的函数按顺序返回，跨 rank 的交接发生在通信调用里。[入口与专家计算分支](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/moe_comm_method.py#L136-L186) · [AllToAllV 选择的 dispatcher](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/moe_comm_method.py#L273-L286)

1. `token_dispatch()` 读源端的 `topk_ids`。例如 A 的两个目标 E2、E3 都在 rank 1，rank 0 的 A 会展开成两行，跟其他行一起按 split 通过 AllToAllV 发出。rank 1 从自己的同一次交换收到它们，整理成本地两位专家能读取的输入。
2. 回到 rank 1 本地的 `fused_experts()`，打开对应量化方法的路径时，`apply_moe_mlp()` 用接收的激活和各本地专家的行数做计算。算出的两行各只代表一位专家对 A 的贡献。
3. `token_combine()` 拿到专家输出和先前保留的 `combine_metadata`，把收发双方的分段长度互换，再将结果按来源送回。rank 0 的 `_combine_postprocess()` 用自己保存的输入行号和 `topk_weights` 把两份贡献加回 A 的同一行。接收专家的 rank 无需知道 A 是哪个用户请求。[源端到专家端的交换](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L522-L584) · [专家端的反向交换](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L586-L605) · [源 rank 恢复原来的行顺序](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L736-L749)

<!-- DETAILS: 源码对照：AllToAllV 的分片长度、专家分组和反向交换 -->

### AllToAllV 的张量重排与结果归还

沿 Ascend 的 `TokenDispatcherWithAll2AllV`，设源 rank 的隐藏状态为 `[T,H]`，物理专家 ID 和路由权重均为 `[T,K]`。`_preprocess` 对专家 ID 做直方图，并按目标 rank 求和得到 `input_splits`。各源 rank 再 AllGather 这份直方图，形成 `[EP,E]` 的计数表，`E` 是本次路由使用的物理专家总数。接收者取本地专家的列，沿专家轴求和得到按来源排列的 `output_splits`，沿来源轴求和得到传给 grouped GEMM 的 `group_list`。[直方图与 split 数组](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L643-L686)

取“每个 token 选下一个 rank 的两位专家”的路由。rank 0 的十行都选 E2、E3，两个专家在 rank 1。rank 0 的 `input_splits=[0,20,0,0]`。rank 1 从 rank 0 接收二十行，所以 `output_splits=[20,0,0,0]`，本地专家计数为 `[10,10]`。`npu_moe_token_permute` 按 `topk_ids.numel()` 生成二十行，原来的每行激活在两个专家的区间各出现一次。[源端重排与 dispatch](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L502-L584) · [展开行数与排序参数](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L607-L647)

接收缓冲按来源 rank 分段。多个来源命中同一位专家时，接收侧用第二次重排把它们归到同一个连续专家段，供 grouped GEMM 读取。Combine 先撤销这次重排，再交换 `input_splits` 与 `output_splits` 的收发角色做反向 AllToAll。每个源 rank 保留了逆重排索引和路由权重 `topk_weights`。专家结果返回后，源 rank 用它们按原来的输入行加权合并，恢复 `[T,H]` 的输出。[接收端专家重排](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L688-L725) · [反向交换](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L586-L605) · [恢复输入行顺序并加权](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L727-L749)

<!-- /DETAILS -->

把接收缓冲缩到可以逐行看的大小。另取两个 rank，每个 rank 只有一条输入，分别叫 A、B。rank 0 放 E0、E1，rank 1 放 E2、E3。这一轮 A 和 B 都选中了 E2、E3。沿上述 AllToAllV 路线，每个源 rank 的 `input_splits` 都是 `[0,2]`。rank 1 的 `output_splits=[2,2]`，它收到来自 rank 0 的两行，也把自己送给本地专家的两行放在接收缓冲中。因此四行里只有 A 的两行跨卡。

![rank 1 对 A、B 的四个专家任务先按专家分组，算完再恢复为按来源分段；中间两行在图中交换了位置。](../dist/assets/ep-receive-permutation.svg)

图中 A2 是“A 的激活交给 E2”这一次任务。按来源排列时，一行 A2 后面紧跟 A3；grouped GEMM 却需要连续的 E2 输入与连续的 E3 输入，所以一种合法的分组排列是 `[A2,B2 | A3,B3]`，`group_list=[2,2]`。这里的两个 2 数的是每个专家收到多少行。上面的 `output_splits=[2,2]` 恰好数字相同，数的是每个来源送来多少行。若 B 改选 E2、E0，rank 1 改为从 A、B 各收 2、1 行，本地 E2、E3 的任务数则变成 2、1；若 B 改选 E3、E0，收的行数仍为 2、1，两位专家的任务数会变成 1、2。[生成两类计数的两个求和轴](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L643-L686)

把最后一种情况写成 rank 1 的接收计数表。A 选 E2、E3，B 选 E3、E0，B 的 E0 去了 rank 0。

| 来源 | 本地 E2 | 本地 E3 | 按来源读每行之和 |
| --- | --- | --- | --- |
| rank 0 的 A | 1 | 1 | 2 |
| rank 1 的 B | 0 | 1 | 1 |
| 按专家读每列之和 | 1 | 2 | 共 3 行 |

在 `_preprocess` 中，rank 1 按来源得到 `output_splits=[2,1]`，按专家得到 `group_list=[1,2]`。如果为三个接收位置编号，0、1 来自 A，2 来自 B。回传时仍要把两行还给 rank 0，给本地留一行。把 `group_list` 当作回传长度，第一段就少还一行。总数都是 3，校验总数发现不了错误。

再从 B 的源头看，rank 1 发给两边各一行，所以它自己的 `input_splits=[1,1]`。它只发出 2 行，却收到 3 行。这里正好能看出为什么本地 Router 算好发送量，仍得等其他 rank 的计数，才能给收数据的调用填好分段长度。

回到图中 A、B 都选 E2、E3 的四行，只看输出向量的一个分量。假设按专家算出的数是 `[A2=10,B2=4 | A3=2,B3=8]`。Combine 先用接收端保留的索引恢复为 `[10,2 | 4,8]`，再把前两行还给 rank 0，后两行留给 rank 1。设 A 的路由权重是 `[0.75,0.25]`，它的这个分量等于 `0.75×10+0.25×2=8`。B 用 `[0.25,0.75]` 得到 7。跳过第一次逆重排，rank 0 会错把 B 的 4 当成 A 的第二项，得到 8.5，尽管两边收到的张量形状完全正确。[接收端的逆重排与反向通信](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L586-L605) · [源端按路由权重合并同一行的结果](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L727-L749)

## 同样八十次专家任务，为什么通信量不同？

把八个专家固定为 `rank 0: E0/E1`、`rank 1: E2/E3`，依次类推。每个源 rank 有十个 token。下面三组构造始终有四十个 token、八十次专家任务，而且每个 rank 都承担二十次任务：

| 构造路由 | 每个 token 选择什么 | 按目标 rank 去重后的远端副本 |
| --- | --- | --- |
| 两个专家在同一 rank | 选下一个 rank 的两位专家 | 40 份 |
| 两个目标 rank | 分别选后续两个 rank 的一位专家 | 80 份 |
| 混合本地与远端 | 每个源 rank 的前五个 token 选本地的两个专家，后五个 token 从后续两个 rank 各选一个专家 | 40 份 |

这里给定“每个 token 对每个目标 rank 只发一份”的教学规则。同一目标 rank 收到一份激活后，可供该 rank 的两次专家计算使用；本地专家不需要跨 rank 传入。真实后端是否这样去重、在什么阶段展开专家行，应另查实现。

**试一试。** 保持这个教学规则。一个 Token 选中一个本地专家和一个远端专家，产生多少次专家任务？要发出几份输入激活？

<!-- DETAILS: 核对答案 -->

两位专家各算一次，共两次任务。源 rank 上的专家直接读本地输入，只向远端专家所在的 rank 发一份激活。若要统计往返流量，远端专家算完后还要发回结果，那一程需要另外计数。

<!-- /DETAILS -->

AllGather 对照让每个 token 到达另外三个 rank，远端副本总数固定为 `40×3=120`。选 `H=4096`、BF16，每份激活为 `4096×2=8192 B=8 KiB`，则送达远端的输入激活数据量为：

```text
AllGather 对照：       120 × 8 KiB = 960 KiB
两个专家在同一远端 rank：40 × 8 KiB = 320 KiB
两个远端 rank：         80 × 8 KiB = 640 KiB
混合本地与远端：        40 × 8 KiB = 320 KiB
```

<!-- EP_LAB -->

保留「两位专家在同一张卡上」，把定向发送从「每个目标 rank 一份」切到「每个专家任务一份」。专家任务仍为 80，矩阵中每个源 rank 发往下一张卡的行数从 10 变为 20，四个源 rank 合计从 320 KiB 变为 640 KiB。再选「两个目标 rank」，两种规则都会发 640 KiB，因为同一行的两位专家已经分在不同的卡上。

这里统计的是送达远端的输入激活，不含路由信息、量化尺度、补齐行、协议、结果回传，也没有重复计算中转链路上的搬运。本地计算仍要读取设备内存。因此 `960/320=3` 只表示本例中这一项数据量的比例，不是三倍加速。

Ascend AllToAllV 按专家任务展开行，同一远端 rank 上的两个专家各有一行。沿用 BF16、`H=4096`，关闭传输量化，这组路由的 Dispatch 激活量应按 `40×2×8 KiB = 640 KiB` 推导。若专家输出也为 BF16、宽度仍为 4096，源端在归并前还会接回同等大小的结果。这个数对应传输描述的行数，实测链路流量还需计入计数收集与通信实现。[Dispatch 与 Combine 的实际调用](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L522-L605)

三种路由下，每个 rank 承担的专家任务数相同，源 rank 发往各目标 rank 的数据量却不同。评估 EPLB 布局时，两种分布都要核对。

### 全组少传了数据，最忙的卡会更快吗？

在[实验室](../dist/ep-communication.html#ep-lab)选「每个专家任务一份」，再选 rank 1，先看「两位专家在同一张卡上」。rank 1 发 20 行给 rank 2，从 rank 0 收 20 行，E2、E3 各处理十行。四张卡的 80 行全部跨卡。这时只改 Router，换成「只选 E2 和 E3」。所有输入都找 rank 1，先猜一下远端数据量往哪个方向变。

| 看 rank 1 的同一张定向路由矩阵 | 两位专家在同一张卡上 | 只选 E2 和 E3 |
| --- | --- | --- |
| 横读源 1 那一行，`input_splits` | `[0,0,20,0]` | `[0,20,0,0]` |
| 竖读目标 1 那一列，`output_splits` | `[20,0,0,0]` | `[20,20,20,20]` |
| 按本地专家分组，E2、E3 各做几行 | `[10,10]` | `[40,40]` |
| 全组跨卡的有效输入 | `80×8=640 KiB` | `60×8=480 KiB` |

第二种路由，rank 1 自己的十个 Token 展开成 20 行，都在本地用。其他三张卡各送来 20 行。收数据的缓冲要装 `20+3×20=80` 行，跨卡的只有 60 行。按 BF16、4096 列算，**rank 1 的接收张量要容纳 640 KiB，整个组的远端输入却只有 480 KiB**。两种计数恰好差了 20 行本地输入。

切到 rank 0 再看。它没有收到任何专家任务，却有 20 行发给了 rank 1，回传时要接回对应的 20 行结果。rank 0 的本地专家虽然不用计算，但这批请求还得等 rank 1 算完并返回结果才能继续。全组少传四分之一的远端输入，最忙 rank 的计算却从 20 行增到 80 行。实际先卡在接收容量、专家计算还是结果回传，要结合算子的容量检查和同轮多卡 Trace 才能确定。这里统计有效行，算子若另留对齐行或工作区，需另计。

### 把 Dispatch 改成 INT8，为什么往返仍接近一兆字节？

仍取刚才全部送往远端的 80 行，每行 4096 个特征。固定 AllToAllV、不开 LoRA、普通逐行 INT8 动态量化、专家输出 BF16。开关只改变输入传输。四个源 rank 分别用 `_dispatch_preprocess` 按专家展开和排列自己的 20 行；量化每行后产生 4096 个 INT8 和一个 FP32 尺度。代码先用同一组 split 交换尺度并等待，再交换整数激活并等待。若接收者有多位专家，接下来按专家重新分组时连同行尺度一起重排。[尺度与激活的两次交换](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L522-L573) · [接收侧同步重排](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L695-L715) · [INT8 与逐行尺度的类型](https://github.com/Ascend/op-plugin/blob/255eb455/docs/zh/custom_APIs/torch_npu/torch_npu-npu_dynamic_quant.md#L80-L89)

| 各源 rank 发往其他卡的张量大小 | 关闭传输量化 | 开启逐行 INT8 |
| --- | --- | --- |
| Dispatch 输入激活 | 80 × 4096 × 2 = 655360 B | 80 × 4096 × 1 = 327680 B |
| Dispatch 行尺度 | 0 | 80 × 4 = 320 B |
| Combine 返回专家输出 | 80 × 4096 × 2 = 655360 B | 655360 B |
| 两个方向合计 | 1310720 B（1280 KiB） | 983360 B（960.3125 KiB） |

![按全组源端实际发送的有效专家行计一次。两次输入通信走向目标 rank，Combine 的 BF16 输出沿反方向返回。箭头表示依赖顺序，长度不代表耗时。](../dist/assets/ep-int8-roundtrip.svg)

为什么 320 B 也得传？假设 A 和 B 的某个位置都量化成整数 10，但两行的尺度分别为 0.125 和 0.25。专家读 A 这一项应恢复成 1.25，读 B 才是 2.5。若只重排整数行，尺度仍按原顺序，值可能翻倍，返回张量的形状却完全正确。在这个算例中，整数激活减半，专家计算完仍以原宽度和 BF16 回传。两端合计少传 327360 B，约占原来往返的 25%。这些数字不含 token 计数、协议开销和设备内的重排；尺度交换还多了一次通信调用，端到端时间要在对应形状上测。[反向 AllToAllV 的输入](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L586-L605)

### 同样四十份远端激活，多少需要跨机器？

在实验室固定「两位专家在同一张卡上」「每个目标 rank 一份」。四个源 rank 各发十份，目的地依次是 0→1、1→2、2→3、3→0。现在只改变哪两个 rank 同处一台机器，专家所占的 rank、权重和请求路由都保持原样。

| 两台机器的放置 | 同机另一张卡收到 | 哪些 rank 之间要跨机发送 | 跨机发送的输入数据量 |
| --- | --- | --- | --- |
| 甲放 0、1，乙放 2、3 | 0→1、2→3，各 10 份 | 1→2、3→0，各 10 份 | `20×8 KiB=160 KiB` |
| 甲放 0、2，乙放 1、3 | 0 份 | 四条边各 10 份 | `40×8 KiB=320 KiB` |

第一种放置中，甲机发给乙机 80 KiB，乙机发给甲机也是 80 KiB。表把两个方向的发送相加，每一份只在源端记一次。切到「每个专家任务一份」，每对收发方传输的激活都从 10 行变为 20 行，两种放置方式下跨机发送的激活分别是 320 和 640 KiB。所查 AllToAllV 使用的 split 数组按通信组内 rank 分段，同一输入与专家布局下，更换物理机器不会改写这些分段。做实测还要核对实际 rank 到节点、设备和网口的对应关系，才能把逻辑目的地对上链路计数器。[按目标 EP rank 组织分片](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/token_dispatcher.py#L643-L686)

## Prefill 与 Decode 的通信和计算形状

普通单 token Decode 中，一条请求通常只增加一行 query；Prefill 的一个 chunk 可以带来很多行。这会改变本轮输入量，以及分给每个专家的矩阵行数。投机验证又可能让 Decode 请求一次带来多行，所以选择算子时仍要看实际 batch。

对一个专家，设收到 `n_e` 次有效专家任务，FFN 的矩阵乘可以按这个行数组织。较大的 `n_e` 有机会摊薄权重读取和提交成本；很小的 `n_e` 则更容易暴露启动、路由和通信延迟。这是分析形状的起点，实际效率还受量化、分组 GEMM、对齐和设备实现影响。

回到每 rank 十行、全组 40 行的算例。假定 80 次任务均分给八位专家，E2 收到的矩阵有 10 行。若四个 rank 各只剩一条单 token Decode 请求，同一层共有 `4×1×2=8` 次任务；若仍恰好均分，E2 这次只处理 1 行。E2 的权重形状相同，每次调用能一起用这份权重的行数却差了十倍。实际 Router 也可能把这八次任务集中到少数专家，因此解读一次 grouped GEMM 要读本轮的各专家计数，单看全组总行数推不出 E2 有几行。

Decode 一轮包含多次较短调用时，提交、就绪通知和中间处理可能成为显著开销，适合在相同形状下比较不同融合范围的完整执行路径。Prefill 也可能从融合和分块流水获益，大输入还要检查传输吞吐、接收缓冲和大矩阵计算能否匹配。

AllGather 和定向交换也会随形状改变成本。输入多时，要检查全量聚合带来的副本和缓冲压力；输入少时，要检查计数交换、重排、小消息与同步是否占据主要时间。EP 规模和 top-k 又决定一行可能需要到达多少个 rank，节点内与跨节点链路也不能混作同一带宽。

Prefill 或 Decode 这个名称本身不能决定通信方法。有些 Ascend 路径确实会在较大 batch 回到 AllGather，另一些则回到 AllToAll；有些实现还可以在 Prefill 时把输入分发、专家计算和结果回传合进同一个算子。要判断本轮选中了哪种算子，还需查看实际 token 数、算子容量和硬件对应的选择条件。[运行时通信选择](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ascend_forward_context.py)

## Ascend 通信算子的选择条件

框架会结合硬件、EP 规模、量化格式和本轮输入量选择通信方法。容量以内可能使用 MC2，超过容量后则可能转向 AllGather 或 AllToAll；可用的融合路径还可能优先选中。具体分支随硬件变化，不能只按 Prefill、Decode 分类。

给三个选择函数同一组教学输入：普通 MoE Target，开启 EP，关闭 LoRA 和两种融合了通信与专家计算的实现。TP、PP、PCP 都为 1，16 个 DP rank 组成 EP16；128 个专家平均放置，每张卡 8 个，top-k=2。假设运行时算出的 MC2 容量为 32，传给选择函数的本轮 token 计数先取 32，再只改为 33。这里的 32 是用来检查边界的假设值；上机时要从实际运行配置和日志读容量。[硬件和策略对应关系](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/device/hardware_profile.py#L288-L350) · [共同入口与三个选择函数](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ascend_forward_context.py#L312-L437)

- **A2。** 每张卡有 8 个专家，未超过 24 个专家的上限，16 个 rank 也达到最少 16 的条件。32 行恰好在容量内，选 MC2；第 33 行使最后一个条件失效，走 AllGather。若仍是 32 行却只有 8 个 EP rank，即使每张卡的 16 个专家没有超过上限，也会因为组太小走 AllGather。
- **A3。** 先检查融合候选。本例已关闭融合，于是 32 行走 MC2，33 行超过容量后走 AllToAll。若实际配置启用且通过 CANN MegaMoE 检查，选择器在比较普通 MC2 容量之前就已经返回融合分支。
- **A5。** 本例 32 行在容量内，跨 DP 的并行规模 16 大于 1，选 MC2。到了 33 行，选择器继续比较并行规模和每行所选专家数。这里 `16>2`，选 AllToAll；若另测一个规模为 2、top-k 也为 2 的超容量输入，相等时会走 AllGather。

传入的 33 可以是跨 DP 协调后的最大行数。每行选几个专家与传入多少行是两个口径。例如最大只有 17 行时，按 top-2 算出的 34 次任务已超过 32，但选择器比较的是 17，这一轮仍在容量内。[传入跨 DP 最大 token 数](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ascend_forward_context.py#L159-L167)

<!-- DETAILS: 源码对照：共同入口与 A2、A3、A5 的选择分支 -->

先从 `select_moe_comm_method()` 的共同入口读。非 MoE 不需要选择这条专家通信路径；没有启用 EP，或 EP 组只有一个成员时，会进入 AllGather 类实现，这个类名不表示单成员组还要发生跨卡交换。LoRA 与 EP 的组合则先选择 AllToAll，随后才轮到硬件策略。

下面概括本章核查实现的主要分支，省略模型维度校验等前置条件：

| 硬件策略 | 主要选择条件 | 超出普通 MC2 容量后的路径 |
| --- | --- | --- |
| A2 | 每设备专家数不超过 24、计算出的 EP 规模至少 16，且本轮计数在 MC2 容量内，才走 MC2；否则 AllGather | AllGather |
| A3 | 先检查可用的 CANN MegaMoE；再检查已启用的旧融合路径及 EP≤32 条件；未选融合时，容量内走 MC2 | AllToAll |
| A5 | 可用融合路径优先，MTP drafter 还受量化布局限制；未选融合时，容量内且跨 DP 并行规模大于 1，走 MC2 | 源码的 `world_size_across_dp`≤top-k 时 AllGather，否则 AllToAll |

表中是框架采用的策略，不能据此证明 A2 的 AllGather 在任意大输入上最优，也不能把 A3 的容量分支当成所有硬件的行为。底层算子支持某种产品，也不保证当前框架已把它接进该产品的选择路径。[硬件策略注册](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/device/hardware_profile.py) · [三个选择函数](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ascend_forward_context.py)

<!-- /DETAILS -->

选择函数使用的 Token 数也要查清。Runner 会传入本轮 batch 的 token 计数，并在相关路径取跨 DP 最大值；图 padding、TP 切分和每请求 query 长度又影响后续形状。本例中的八十次专家任务是按 top-k 展开后数出来的。要知道每个算子实际处理多少有效行，还需核对其输入。

<!-- DETAILS: 源码对照：用户配置值与运行时融合分支 -->

以 vLLM-Ascend `985d07c8` 为准，假设一层同时有 Router 选出的专家和每行都会用到的共享专家。启动时传入的 `enable_fused_mc2` 共有四个值。[配置解析](https://github.com/vllm-project/vllm-ascend/blob/985d07c8/vllm_ascend/ascend_config.py#L800-L823)

| 用户传入 | 请求的路径 | 解析后要看什么 |
| --- | --- | --- |
| `0` | 关闭通信与专家计算的整体融合 | 仍可选普通 MC2 等路径 |
| `1` | 自定义 `dispatch_ffn_combine` | 内部值 1，`_megamoe_supported=False` |
| `2` | CANN MegaMoE，单独算共享专家 | 内部值 1，检查能否找到 `cann_ops_transformer` |
| `3` | CANN MegaMoE，同时请求融合共享专家 | 找不到该包会报错。解析成功时内部值 1，`megamoe_shared_expert_fusion=True` |

假设你传了 `3`，在 `FusedMC2CommImpl.fused_experts()` 断点上却看到 `enable_fused_mc2 == 1`。这是正常的归一化。先看校验有没有关闭融合，再看此轮 `_EXTRA_CTX.use_mega_moe`。在这条调用里，它为真才进 `_apply_cann_mega_moe()`，为假走自定义算子。共享专家能否一起交给 MegaMoE，还得核对该层的量化和激活函数。[配置校验与回退](https://github.com/vllm-project/vllm-ascend/blob/985d07c8/vllm_ascend/ascend_config.py#L943-L963) · [算子分支](https://github.com/vllm-project/vllm-ascend/blob/985d07c8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L668-L705)

可用性还受硬件能力、模型和 EP 规模等条件约束。本章没有在目标机器上逐一验证这些启动组合。

<!-- /DETAILS -->

## 跨 DP 的 FULL_DECODE_ONLY 捕获与回放

设四个 DP rank 分别接了 3、5、0、2 条 Decode 请求，每条本轮只算一个 token，TP=1、EP=4。第三个 rank 没有自己的请求，但它持有的专家仍可能收到其他 rank 的激活。每个 rank 独立挑一个图、空 rank 直接跳过，便不能保证下一层 EP 的参与者和调用顺序对齐。这里要同时解决本地形状匹配与跨 rank 协调。[DP 的同步与 dummy 前向](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)

以下沿 ModelRunnerV2 的普通 Decode 路径解释：每条请求本轮都输入一个 Token，源码称为 uniform query。先不加入 PCP、PP、DBO、LoRA 和投机验证。`FULL_DECODE_ONLY` 是配置策略：符合已捕获 Decode 形状的批次使用运行时 `FULL`，其余批次回到 `NONE`。Ascend 沿相同的模式语义执行 ACL graph，具体模型、Attention 和通信算子仍要支持这条路径。[模式语义](https://docs.vllm.ai/en/latest/design/cuda_graphs/) · [Ascend 图执行与后端支持](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/docs/source/user_guide/feature_guide/graph_mode.md)

### 每个 rank 捕获自己的图，使用相同档位

假设预先捕获能容纳 `[1,2,4,8]` 行输入的图，这些容量称为捕获档位。每个 rank 按相同顺序预热和捕获，保存自己设备上的执行图。图内可以包含 MoE 通信，但各设备仍有各自的缓冲地址，通信仍通过 EP 组完成。[描述符与捕获顺序](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/cudagraph_utils.py#L248-L488)

<!-- DETAILS: 源码对照：捕获条件、NPU 上下文与投机长度对齐 -->

MRV2 的描述符除 `num_tokens` 外还带请求数、uniform query 长度等匹配条件。捕获时，Runner 将 `num_tokens_across_dp` 的每一项都设为该档位的容量；Ascend `ModelAclGraphManager` 继承这段管理流程，捕获时切到 NPU communicator，底层图上下文使用 `torch.npu.graph`。因此启动配置与实际捕获集合需要在参与通信的 rank 间一致，包括当前没有本地请求的 rank。[捕获输入与 DP 计数](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/cudagraph_utils.py#L648-L743) · [Ascend 捕获入口](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/aclgraph_utils.py#L204-L240) · [NPU 通信与图上下文](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/utils.py#L180-L205)

若加入固定的投机 query 长度 `q`，uniform 图的实际 token 数还会向上对齐到 `q` 的倍数，并受最大请求数和最大捕获大小约束。原始配置里的档位数不一定等于最终图数。动态 query 长度和可变长 Decode 又有各自匹配分支，不能直接套用本例的单 token 条件。[uniform 捕获对齐](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/cudagraph_utils.py#L265-L340) · [Ascend 按实际描述符登记图参数](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/aclgraph_utils.py#L56-L68)

<!-- /DETAILS -->

### 一轮请求量不同时，先协调再选共同档位

前向开始前，各 rank 先交换本轮输入量和能否使用图。如果有一个 rank 不满足图执行条件，整组都采用 eager，也就是逐次提交算子。全部满足时，再选一个能容纳最大输入量的共同档位。

<!-- DETAILS: 源码对照：CPU 通信组怎样协调图模式与容量 -->

`dispatch_cg_and_sync_dp()` 先获得本地候选，再由 `sync_cudagraph_and_dp_padding()` 在 DP 的 CPU 通信组上汇总 token 数、候选模式、uniform query 长度、query 上界等字段。普通非 DBO 路径先取模式的最小值；只要一个 rank 选择 `NONE`，整组就回到 eager。全部允许图执行时，再按跨 DP 的最大 token 数和已协调的 query 条件重新匹配描述符，把每个 rank 的运行容量统一到选中的档位。[MRV2 的协调函数](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/dp_utils.py#L44-L210)

<!-- /DETAILS -->

没有本地请求的 rank 也不能缺席：它还可能需要替其他 rank 计算专家。EngineCore 因此安排一次 dummy 前向，V2 至少放入一行占位输入。本例的真实行数 `[3,5,0,2]` 在协调入口变成 `[3,5,1,2]`；各自先匹配到容量 4、8、1、2，最后统一选择 8。占位输入不产生用户输出，但这个 rank 仍参加本轮 EP。[空闲 DP 的引擎循环](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/engine/core.py#L2204-L2225) · [Ascend dummy 入口](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/worker.py#L1432-L1440) · [MRV2 dummy 的 query 形状](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/model_runner.py#L792-L815)

![四个 DP rank 先协调模式与档位，再各自回放 FULL8；空 rank 以 dummy 参加，混入 Prefill 则全组 eager](../dist/assets/dp-ep-full-decode.svg)

本例图容量为 `4×8=32` 行，真实请求本轮只贡献 `3+5+0+2=10` 行。剩余 22 行包含 dummy 和 padding，不能记作输出 token 或有效 KV。图中的 EP 节点表示各 rank 按相容的通信顺序执行，块宽没有耗时含义；它也没有假设各 rank 的专家任务数相等。

若第二个 rank 换成五行 Prefill，其本地 batch 就不满足本例的 uniform Decode 图条件，整组转为 `NONE`；其他 rank 仍处理自己的 Decode，只是这一轮不用 full graph。任一 rank 超过最大捕获档位，同样会通过未匹配描述符触发回退。该非 DBO 分支保留各 rank 自己的输入行数，不为图执行强行补到全局最大值。[未命中图的返回值](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/cudagraph_utils.py#L496-L527) · [全组 eager 分支](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/dp_utils.py#L156-L173)

### 回放时仍要更新输入，并保持通信路径一致

选中共同档位后，Runner 更新本轮 Token、位置、页表和 Attention 所需信息，再回放图。Ascend 还用单独的更新流修改 Attention 任务参数。回放复用执行结构和图绑定的固定缓冲区。每轮更新的是缓冲区中的 Token、位置、KV 页号等内容；KV 访问位置随请求变化，不等于图绑定的缓冲区地址改变；提交更新也不表示 CPU 已等到设备完成。[MRV2 输入与回放入口](https://github.com/vllm-project/vllm/blob/ced6857a/vllm/v1/worker/gpu/model_runner.py#L1685-L1909) · [Ascend 的参数更新](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/worker/v2/aclgraph_utils.py#L126-L202)

通信方法也必须一致。Ascend V2 用跨 DP 的最大 Token 数选择 MoE 通信，避免小批次的 rank 走 MC2、大批次的 rank 走另一条路线。Router 每轮仍可选不同专家，但通信实现必须能在已捕获的容量内处理变化，不能在回放途中随意增加 CPU 分支。[MRV2 跨 DP 统一选择](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/platform.py#L727-L744)

例如本章的 AllToAllV 路径会把 split 计数转为 CPU / NumPy 数据。只设置 `FULL_DECODE_ONLY`，不足以证明这条动态 Host 路径能收进 full graph；还要核对实际选择的通信类、量化实现和图支持条件。已有 A5 MC2／MegaMoE 实验采用 eager，尚未验证真实 MoE 模型的跨 DP FULL 捕获和回放。后续模型实测应同时保留各 rank 的协调前后描述符、实际 replay 记录、空 rank 与回退场景，并在同权重、同输入下核对输出，再比较未带 profiler 的整轮时延。[AllToAllV 的 Host split 数据](https://github.com/vllm-project/vllm-ascend/blob/f9c8e0bd/vllm_ascend/ops/fused_moe/token_dispatcher.py#L643-L668)

### 先核对跨 DP 协调，再验证 HCCL 图回放

CPU 实验先启动两个进程，用 Gloo 通信验证上述协调规则。测试直接提取固定源码中的协调函数和图匹配方法，函数体未改动；测试程序提供 `[1,2,4,8]` 这组捕获档位和请求形状。它没有启动模型或捕获设备图，验证的是模型图外的模式与容量选择。[脚本与固定来源](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/parallel-graph)

| 双 rank 输入场景 | 协调入口 token 数 | 返回模式与各 rank 行数 |
| --- | --- | --- |
| 不等长 Decode | `[3,5]` | FULL，`[8,8]` |
| 第一个 rank 无请求，另一个执行 Decode | `[1,5]`，测试程序为第一个 rank 提供占位输入 | FULL，`[8,8]` |
| 第二个 rank 有五行 Prefill 输入 | `[3,5]` | NONE，`[3,5]` |
| 第二个 rank 的输入超过最大捕获档位 | `[3,9]` | NONE，`[3,9]` |
| 两侧都空闲 | `[0,0]` | NONE，`[0,0]` |

CPU 实验中，五种场景各独立启动两次，共得到 `5 场景×2 rank×2 次=20` 条记录，返回模式和行数全部符合预期。全空闲案例只检查辅助函数返回零行，不表示真实引擎还会执行一次空模型前向。这组 CPU 结果验证了 AllReduce、描述符匹配和回退，没有捕获设备图。[CPU 逐 rank 结果](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/parallel-graph/results/dp-protocol-cpu.json)

A5 双卡实验沿用从同一版源码的抽象语法树（AST）中提取的函数和相同的捕获档位。两个进程先在 CPU 上用 Gloo 协调 DP，再运行 HCCL 设备通信与 `NPUGraph`。图内把激活和目标专家编号 AllGather 到两侧，每个 rank 用一个标量专家处理属于自己的行，最后 AllReduce 合并结果。每行包含 4 个 FP32 值，两个专家分别乘以 1 和 2；它用于核对通信与回放，不是实际 MoE 层。

这次实验特意保留了「一张卡没有自己的请求」的场景。打开 `empty_partner_dummy`，rank 0 收到 0 条请求，rank 1 有 5 条。协调时给 rank 0 报 1 行占位，把两边都派到容量 8。进设备图之前，脚本先把每边的 `x[8,4]` 清零，`destinations[8]` 全填 −1，再写入各自真实行。rank 0 连一行真实输入都没有，怎么证明它确实替别人算过？[输入与参考值](https://github.com/Tflowers-0129/inference-wiki/blob/11e4cf76/experiments/parallel-graph/parallel_graph_probe.py#L25-L57) · [按真实行填入固定缓冲](https://github.com/Tflowers-0129/inference-wiki/blob/11e4cf76/experiments/parallel-graph/parallel_graph_probe.py#L221-L252)

跟住 rank 1 的第 1 号行，从 0 开始数。两边先收集激活和目标编号。rank 0 占前八行，rank 1 占后八行，所以这条输入在两边收集后的全局行号都是 `8+1=9`。只有 `destinations[9]` 指定的那一侧给出非零贡献，另一侧写零。下面用脚本的造数公式复算两次输入，未从 Trace 读取单行值。

| 回放编号 | rank 1 本地行 1 | 目标 `(行号+源 rank+回放编号)%2` | 两侧结果相加后的全局行 9 |
| --- | --- | --- | --- |
| 0 | `[12,13,14,15]` | `(1+1+0)%2=0` | rank 0 乘 1，得到 `[12,13,14,15]` |
| 1 | `[112,113,114,115]` | `(1+1+1)%2=1` | rank 1 乘 2，得到 `[224,226,228,230]` |

假如第一次 rank 0 只发空输入、完全跳过专家计算，rank 1 那边该行的目标又不等于 1，合起来就只剩四个零。这条真实输出能与参考相等，正好检查了空 rank 对另一侧的贡献。注意探针用 AllReduce，两边得到的都是完整 16 行，然后各自截回自己的 8 行。rank 0 验收自己那一段仍应全零。前文生产路径的 ReduceScatter 在通信里就完成了结果分段，读探针时不要把两种收尾混在一起。[设备图里的通信与掩码](https://github.com/Tflowers-0129/inference-wiki/blob/11e4cf76/experiments/parallel-graph/parallel_graph_probe.py#L187-L199) · [分段取回与校验](https://github.com/Tflowers-0129/inference-wiki/blob/11e4cf76/experiments/parallel-graph/parallel_graph_probe.py#L262-L273)

两个 rank 都完成容量 1、2、4、8 的捕获及零输入回放，共 8 条捕获记录。五种场景共留下 10 条逐 rank 记录，全部符合上表；全空闲不运行设备计算。其余场景各用两组输入，16 次逐 rank 输出检查全部通过，其中 8 次为图回放、8 次为 eager，输出与 Python 参考逐元素相等，padding 为零，缓冲地址保持不变。

改变 Token 值和目标专家的图回放只覆盖容量 8；容量 1、2、4 仍只有零输入结果。eager 时，教学通信另把每侧输入补到最大行数，不能把这个容量误读成 DP 协议返回的行数。

这次设备已有 UB 总线告警 `81AF8009`，通过校验不表示设备健康。探针没有执行完整 ModelRunnerV2、Attention、MC2 或真实 EP 模型；本次也没有 profiling 或时延测量，不能据此推导 FULL 图的性能收益。[A5 捕获与输出检查、源码校验值](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/parallel-graph/results/a5-npu-20261118.json) · [复现方法与边界](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/parallel-graph)

## 普通 MC2 和 Fused-MC2 分别把哪些步骤合成了一个算子？

普通 MC2 用多个外部调用分别处理输入分发、专家 MLP 和结果回传。Fused-MC2 用一个融合算子完成这些步骤。两条路线复用 MC2 的输入准备和收尾布局。源码类分别是 `MC2CommImpl` 与 `FusedMC2CommImpl`，后者覆盖 `fused_experts()`；这个方法名本身不能说明一次调用里融合了多少工作。[两条通信实现](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/moe_comm_method.py#L136-L196)

### 普通 MC2 的默认局部融合

先固定 W8A8、SiLU、默认开启的 `fusion_ops_gmmswigluquant`。普通 MC2 的主要外部调用是：

```text
npu_moe_distribute_dispatch_v2
  → grouped_matmul_swiglu_quant_weight_nz 〔GMM1 + SwiGLU + Quant〕
  → npu_grouped_matmul                  〔GMM2〕
  → npu_moe_distribute_combine_v2
```

<!-- DETAILS: 源码对照：普通 MC2 的局部融合分支与 tiling -->

专家权重以列表存放时还可能走对应的 tensor-list 接口。只有关闭上述局部融合，才会把中间部分展开为 GMM1、`npu_dequant_swiglu_quant`、GMM2 三个调用。因此普通 MC2 的默认泳道不能直接画成五个完全分离的 Kernel。[W8A8 的局部融合与非融合分支](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L415-L552) · [Dispatch / Combine 调用](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/token_dispatcher.py#L242-L275)

这个局部融合算子有两种调度方式。普通 tiling 先完成主要的 GMM 计算，再做向量计算。split-workspace tiling 使用两份工作区，下一片的矩阵计算可以与上一片的激活、量化重叠。具体选择取决于输入形状和可用工作区。下面的模拟只展示这个算子的总区间。[局部融合的两个内核分支](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/gmm/grouped_matmul_swiglu_quant/op_kernel/grouped_matmul_swiglu_quant.cpp#L73-L90) · [tiling 选择](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_tiling.cpp#L219-L246)

<!-- /DETAILS -->

Python 按顺序提交这几个调用：MLP 等 Dispatch 的输入就绪，Combine 等 MLP 的专家结果就绪。在普通 MC2 的路由专家路径上，Python 没有把这三项工作分派到三条不同的流。Host 可以在上一项设备计算完成前提交下一项。可选的多流事件用于协调共享专家的计算。[提交与事件位置](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/moe_comm_method.py#L154-L184)

### 自定义 Fused-MC2 与 CANN MegaMoE

`enable_fused_mc2` 归一化之后，实际调用入口还要看 `FusedMC2CommImpl.fused_experts()` 的分支。

| 路线 | 主要入口 | 执行边界 |
| --- | --- | --- |
| 普通 MC2 | `TokenDispatcherWithMC2`、`apply_moe_mlp()` | Dispatch、MLP、Combine 是不同外部调用；MLP 内可局部融合 |
| 自定义 Fused-MC2 | `torch.ops._C_ascend.dispatch_ffn_combine` | 输入路由、专家 FFN、回传与还原收进一个自定义算子 |
| CANN MegaMoE | `_apply_cann_mega_moe()` 调用算子包接口 | 同样把分发、计算和回传合成一次调用，使用对应的对称通信缓冲和参数格式 |

Fused 的两条路线都获得权重、路由、概率和通信上下文，但不能把它们的内部调度直接等同。下节能逐行展开的，是仓库内 W8A8 自定义 `dispatch_ffn_combine`。要确认 CANN MegaMoE 的内部调度，还需查看它自己的实现。[Fused 的两条调用分支](https://github.com/vllm-project/vllm-ascend/blob/985d07c8/vllm_ascend/ops/fused_moe/moe_comm_method.py#L668-L705) · [CANN MegaMoE 算子说明](https://gitcode.com/cann/ops-transformer/tree/master/mc2/mega_moe)

![逐步对照普通 MC2 和 Fused-MC2 各自融合了哪些计算和通信步骤。局部融合随实现变化](../dist/assets/ep-fusion-boundaries.svg)

图中画了五段计算，不能据此推断实际启动了几个 kernel。Fused-MC2 把 Dispatch、专家计算和 Combine 都放进一次调用。对照时还要注明普通 MC2 已经融合了哪些步骤。DeepGEMM 的同名 Mega MoE 则属于自己的实现，不能据名称互相证明硬件支持或性能。[DeepGEMM Mega MoE](https://github.com/deepseek-ai/DeepGEMM#mega-moe)

## 自定义 Fused-MC2 中，通信和计算分别要等什么？

一个专家的输入到齐后，能否先开始计算，而不用等其他专家？自定义 W8A8 Fused-MC2 在算子内部安排这种协作：AIC 负责矩阵计算，AIV 负责搬运和向量计算，双方用就绪标记交接。源码入口声明 `KERNEL_TYPE_MIX_AIC_1_2`，AIV 进入 `DispatchAndCombine()`；这里的并行发生在同一算子内部。[混合核入口](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine.cpp#L22-L31)

### AIV 与 AIC 的执行顺序

把同类核的工作聚合起来，可以分两行看执行顺序：

```text
AIC 每核：GMM1 的本地专家循环 → 等第一组激活结果 → GMM2 的本地专家循环
AIV：路由/量化与计数交换 → 按专家 Dispatch → 两组 SwiGLU/再量化
     → 跟随 GMM2 进度回传 → 跨 rank 同步 → unpermute / 加权归并
```

<!-- DETAILS: 源码对照：每核顺序、通信窗口和搬运路径 -->

每个 AIC 核先执行自己的 GMM1，再按就绪标记启动 GMM2。源码在这两步之间没有设置要求全设备所有 AIC 核到齐的屏障。[AIC / AIV 分支](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L216-L231)

这条自定义路径用 HCCL 上下文取得本地及远端 window 地址。Dispatch 通过 AIV 的搬运路径，把 peer GM 的激活经 UB 搬到本地 GM；Combine 再把结果写回来源 rank 的窗口。不能据 HCCL 上下文的存在，额外画一条未经确认的独立 HCCL 通信 stream。[通信窗口](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/utils/hccl_shmem.hpp#L84-L145) · [输入搬运与就绪通知](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L842-L867)

<!-- /DETAILS -->

### 四个本地专家的就绪与等待

下面用两个 rank、每 rank 四个非空专家观察等待关系，固定 TP=1、W8A8+SiLU，不启用共享专家多流。这与前面四 rank 的副本计数是两个独立例子。专家记作 e0～e3，G1、S、G2 分别表示第一段矩阵计算、SwiGLU/再量化、第二段矩阵计算。先看 e0：它收到输入便可启动 G1，同时 AIV 继续搬运 e1 等专家的输入。后面的交接仍受激活分组和就绪标记约束。

<!-- DETAILS: 源码对照：四个专家的等待点与 Combine 分支 -->

| 交接位置 | 源码中的等待条件 | 四专家示意中的表现 |
| --- | --- | --- |
| Dispatch → GMM1 | 每个本地专家输入完成后发布对应就绪 flag，GMM1 计算该专家前等待此标记 | G1(e0) 可以与 D(e1) 等后续输入搬运交叠 |
| GMM1 → 第一组 S | AIV 先走完全部 Dispatch，再等第一组 GMM1 结果 | `epilogueGranularity=E-1=3`，S0 处理 e0～e2，可与 G1(e3) 交叠 |
| 第一组 S → GMM2 | 当前 AIC 跑完自己的 GMM1，再等第一组向量结果 | G2(e0) 开始；AIV 继续处理第二组 S1(e3) |
| 第二组 S → 后续 GMM2 | `groupIdx+1==epilogueGranularity` 时再次等 flag | 处理 e2 的 G2 之前就要等待第二组结果 |
| GMM2 → Combine | AIV 处理完两组 S 后，再按 GMM2 专家进度等待与回传 | C(e0) 可以与 G2 的后续专家段交叠 |

这里的分组、等待点来自这条 W8A8 内核，不是任意 token 小块的通用规则。[GMM1 等待与两次通知](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L450-L535) · [GMM2 的第二次等待](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L555-L591) · [激活分组与回传入口](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L920-L977)

当本 rank 的输入行数 M 满足 `M×topK≤4096` 时，内核选择 CombineV2，超过这个范围则选择 CombineV1。下面按 CombineV2 分支演示四个专家各自的计算和回传进度。实际搬运还取决于各 AIC 负责的 tile，并会继续按行细分。[Combine 分支选择](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L254-L258) · [更细粒度回传](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L1025-L1089)

<!-- /DETAILS -->

<!-- EP_TIMELINE -->

**先把进度停在第一个专家算完 G1 的地方。** 选择「相近的通信与矩阵时长」，看自定义 Fused-MC2 的 rank 0。以下时刻都取自播放器里的模拟参数，单位是格。

1. `D0` 在 3.55 结束，`G1·0` 从 3.55 算到 5.35。此时 `D1` 在 3.55～4.95 搬输入，整段都与 `G1·0` 重叠。等第一个专家的数据就能开工，不必等四位专家全部收完。
2. 5.35 时，e0 的第一段矩阵结果已有了，为什么还没做激活？`S0` 一次处理 e0～e2。搬完 `D3` 是 7.75，算完 `G1·2` 是 8.95。两道条件都满足的最早时刻是 `max(7.75,8.95)=8.95`。这时 `G1·3` 正好可以与 `S0` 一起开始。
3. `G2·0` 到 12.50 才出结果，`C0` 随即回传，和 `G2·1` 重叠。要把结果放回原来输入对应的行，还得等本轮所需的回传和跨 rank 同步都完成。第一个专家先回传，不等于这一层已经能交付输出。

换成「通信搬运较长」，仍点 `S0`。这次 `G1·2` 在 11.25 已完成，`D3` 却到 12.55 才结束。那 1.30 格是 AIV 还在搬 e3 的输入，尽管 `S0` 只处理前三位专家，负责它的 AIV 此时腾不出手。再换「逻辑 rank 1 输入晚到」，看 rank 0 的 `D0` 为什么从 2.15 推迟到 6.15。播放器约定双方都完成准备才开始这次交换，可以沿依赖找到对端。这三个场景用来读先后关系，实机上要核对相应事件才能解释空白。

默认对照保留普通 MC2 的 GMM1+SwiGLU+Quant 局部融合，只把这个算子的总区间画出来。取消勾选后，才展示关闭局部融合的受控教学配置。两种情况都把 Host 提交与 Device 执行分开，不要求 Host 等每个算子完成才提交下一项。

![MC2 与自定义 Fused-MC2 的源码依赖泳道，保留普通 MC2 默认局部融合，并展开自定义算子的 AIV / AIC 协作](../dist/assets/ep-overlap-swimlanes.svg)

播放器和静态图共用一组模拟时长，横轴每格只表示一个模拟时间单位。块的宽度、输入到达的先后和同一行任务的串行顺序都是模拟的设定。各行按工作类型分组，实际设备上的 stream 编号和内核耗时需要实测。普通 MC2 只画出默认局部融合算子的总区间，两张图的终点不能用于计算加速比。点击事件可以查看对应源码、它要等待的任务，以及后续哪些任务会使用其结果。

收到一个专家的结果后，什么时候才能把这一行交给下一层？这条自定义内核明确在 Combine 后进行 `CrossRankSync()`，然后 unpermute 并按概率合并；普通 MC2 的输出则在自身 Combine 接口结果可读后交给下游，不能凭空为它补上同名的显式屏障。融合扩大了协作边界，也保留了这些依赖。[同步与加权还原](https://github.com/vllm-project/vllm-ascend/blob/main/csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp#L957-L977)

## 算子内流水、共享专家多流与 DBO

自定义 Fused-MC2 按专家和激活分组安排算子内流水。满足模型与实现条件时，共享专家计算可以和 routed experts 的部分通信交错。分析这两路工作时，先找出各自的输入就绪点和结果合并点，再检查能否在各自的流上执行。

DBO 在一轮前向内把 batch 拆为两个 microbatch，用一份的计算覆盖另一份的通信。每份仍要保留自己的输入边界、KV 地址和执行状态。vLLM 在 MoE 通信处设置交接点，让两个 microbatch 在通信与计算之间切换。Host 提前安排后续批次则发生在模型前向之外。[DBO 设计](https://docs.vllm.ai/en/latest/design/dbo/)

因此可以分别记录三种粒度：算子内部的数据块、同一前向的独立分支、两份 microbatch。把时间线上的通信和计算放在不同的行，只说明它们被分开记录；要声称发生重叠，还应看到输入已就绪、执行区间实际交叠，并核对后续算子开始使用结果时，还需要等多久。

拆 microbatch 还可能改变每专家的 GEMM 行数和 padding，前后对照需要记录这些变化。

### 生产案例 · 共享专家多流遇到 Fused-MC2 死锁

共享专家沿 TP 切分权重时，算完后还要走 TP 通信。上游修复记录了这样一种卡住的配置：打开 Fused-MC2 和共享专家多流，同时关闭 `enable_shared_expert_dp`。融合 MoE 算子和共享专家的 AIV 模式 TP 通信分属两条流。若一张卡先进入融合算子，另一张卡先进入 TP 通信，两边都可能等对方进入自己所在的通信，服务就挂住了。[死锁触发条件](https://github.com/vllm-project/vllm-ascend/pull/12237)

当前主线在解析融合模式后自动关闭 `multistream_overlap_shared_expert` 并打印告警。排查时先看生效配置。若继续看 Trace，要在同一轮检查相关 rank 的融合算子和共享专家 TP 通信提交次序。单 rank 的一段长通信不足以定位这个死锁。[已合入的配置规避](https://github.com/vllm-project/vllm-ascend/pull/12237) · [主线配置解析与告警](https://github.com/vllm-project/vllm-ascend/blob/c12397a0/vllm_ascend/ascend_config.py#L800-L823) · [关闭多流的校验](https://github.com/vllm-project/vllm-ascend/blob/c12397a0/vllm_ascend/ascend_config.py#L943-L958)

还有一种安排能让共享专家与路由专家一起在 CANN MegaMoE 内计算和合并。`enable_fused_mc2=3` 请求走这条路，设为 `2` 时共享专家仍单独执行。A5 的 MXFP 和 A3 的 W8A8 由两个改动分别接入。A3 的扩展已于 2026-11-23 合入，部署旧版本时先查是否含该提交。[A5 MegaMoE 共享专家融合](https://github.com/vllm-project/vllm-ascend/pull/18053) · [A3 W8A8 扩展](https://github.com/vllm-project/vllm-ascend/pull/22207)

在这个合入版本里，`_setup_megamoe_shared_fusion()` 对 A3 的路由专家检查 W8A8，对 A5 则允许 W8A8MXFP、W4A4MXFP 或 W4A8MXFP。接着还会核对激活函数。同一次调用只能传一组激活参数，如果共享专家不设限幅而路由专家使用带限幅的 SwiGLU，共用参数就可能改掉其中一边的结果。这一层会保留独立的共享专家前向。[按设备检查量化格式与激活参数](https://github.com/vllm-project/vllm-ascend/blob/985d07c8/vllm_ascend/ops/fused_moe/shared_experts.py#L174-L298)

## 融合算子的布局与容量约束

先查量化和布局。通信可以携带量化后的激活及尺度，FFN 又要消费对应的权重格式、尺度与激活函数。CANN MegaMoE 对不同产品支持的组合并不相同；框架还需准备匹配的权重列表、通信缓冲和接口参数。某个 BF16 示例能跑，不能证明同模型的另一量化格式也会走相同内核。[CANN 算子接口](https://gitcode.com/cann/ops-transformer/tree/master/mc2/mega_moe) · [量化与接口适配](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_moe/moe_utils.py)

融合算子要分别给每 rank 的原始输入行和 Dispatch 后的接收行预留容量。接收行数由所有源 rank 的路由决定，可能远大于本地输入量。全局任务总数相同时，热门专家仍可能让所在 rank 收到更多数据。

在所查 CANN 路径中，各 rank 按一致的本地输入容量建立对称缓冲，另设接收容量。这里要分清两种超量。所引输入检查会比较本地实际输入与 `max_num_tokens_per_rank`，超出直接报错。下面讨论的 `mega_moe_max_tokens` 限制的是 Dispatch 后的接收行数。选择函数优先选中融合分支，也不保证超量后自动切回 AllToAll。[本地输入超量的检查](https://github.com/vllm-project/vllm-ascend/blob/1bf75989/vllm_ascend/ops/fused_moe/moe_comm_method.py#L473-L486)

用四个 rank、每 rank 两位专家说明这两个上限。假定每个源 rank 的配置最多发起 10 行，每行选两位不同专家。如果本轮每个 rank 都发满 10 行，而且 40 行全部选 E2、E3，rank 1 的两位专家合计要处理 `4×10×2=80` 行。另三个 rank 各收到零行专家任务，仍须参与集体通信。换成均衡路由，每个 rank 只收到 20 行，但服务启动时预留的输入容量相同。

所查算子适配按 `每个源 rank 的输入行数上限 × EP 组大小 × min(top-k, 每 rank 专家数)` 推导安全接收上限，本例是 80。最后取较小值，是因为一行最多选 top-k 位专家，也最多命中同一目的 rank 上的全部专家。该快照中，`mega_moe_max_tokens=0` 把自动计算交给算子；若显式设为 32，均衡路由可容下，刚才的集中路由却超出 48 行。适配层日志提示这种接收超量可能造成精度下降。排查时要同时留存启动时解析出的两种容量、本轮按目的 rank 的行数及固定输入的输出校验。[安全上限、显式值与接收超量告警](https://github.com/vllm-project/vllm-ascend/blob/92b6354a/vllm_ascend/ops/fused_moe/moe_comm_method.py#L395-L452)

最后查通信拓扑与实际瓶颈。节点内链路、跨节点 RoCE、通信域规模，以及通信任务与矩阵计算竞争的设备资源，都会影响可以覆盖多少时间。若链路持续是最长的一段，提升计算吞吐甚至可能让通信尾部更明显。融合能否缩短整轮，需要在相同模型、精度、路由和拓扑下对照，不能从算子名字推断。

## 用 Trace 核对算子选择与时延

排查时，把同一轮、同一层的配置输入与实际执行记录放在一起。先记录每 rank 的真实输入行数、padding 后行数、query 长度、top-k、专家任务数，以及本轮选中的通信类和实际算子。P/D 标签可以保留，但它不足以恢复这些字段。

| 要解释的问题 | 需要对齐的证据 | 能排除的误判 |
| --- | --- | --- |
| 为什么这轮走 AllGather / AllToAll / MC2 / 融合路线 | 选择函数输入、硬件策略、容量、量化和有效配置 | 仅凭请求处于 Decode，就认定一定用了 MegaMoE |
| 通信是否真的变少 | 源到目的行数、去重与本地聚合规则、传输格式和链路字节 | 把八十次专家任务直接换成八十份网络载荷 |
| 长通信区间在做什么 | 发送前输入就绪、对端到达、通信事件及后续算子等待输入的区间 | 把等对端生产数据的时间全记成链路慢 |
| 一部分数据的通信能否与另一部分数据的计算重叠 | 相关 rank 的通信与计算区间、分块就绪、计算开始时间 | 把异步 API 返回或两条 stream 当成重叠收益 |
| 融合后服务是否更快 | 同条件的 MoE 层时间、整轮时间、吞吐和 TTFT / ITL / TPOT | 只凭 Kernel 数减少，就认定端到端时延下降 |

对比 AllGather 与定向交换时，固定逻辑路由、专家放置和有效工作量；对比普通 MC2 与 Fused-MC2 时，还要固定量化、拓扑与可比较的输入形状。若拆批、padding 或专家副本同时改变，就把这些变化单独列出来，否则无法归因。

通信与计算重叠以后，不能再把 Trace 中各区间时长直接相加当作整轮时间。应查看后续算子开始前，还在等待什么：它可能是远端输入、专家结果、回传尾部或缓冲复用。正式采集也要避免随手打印 Device Tensor，防止加入新的 Host 回读。

## A5 实操：MC2 分步调用与 CANN MegaMoE

### 同一份权重与路由的正确性校验

本次使用 Ascend950DT 的两张空闲卡，EP=2、TP=1，八个专家，每 rank 四个，top-k=2，隐藏维度与 FFN 中间维度均为 1024。输入为 BF16，权重与激活采用 W4A8MXFP 路径，激活函数为 SiLU，执行模式为 eager。每 rank 分别输入 8、32 行；不加载模型 checkpoint，也不包含 Attention、Router 网络或在线调度。[固定源码、环境与结果](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/results/a5-moe.json)

脚本使用目标实现的权重处理函数，从同一份量化权重分别生成普通 GMM 与 MegaMoE 所需布局。两种实现共享输入、top-k 专家 ID 和概率；MegaMoE 直接调用生产 `_apply_cann_mega_moe()` 入口，普通 MC2 在本次测试中分开调用 Dispatch、GMM1、SwiGLU/量化、GMM2、Combine。权重转换、通信组和对称缓冲初始化放在测量外。本次验证了这些算子的执行，没有覆盖整个配置选择函数。[可复现脚本与来源](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/a5-moe.py)

四组 rank／形状结果逐元素一致，最大绝对误差和相对 RMSE 均为 0。为独立校验任务数，脚本先在各源 rank 按专家 ID 计数，再跨 rank 求和，取出本 rank 各专家对应的计数。8 行时两 rank 分别承担 12、20 次任务，总计 `2×8×2=32`；32 行时为 71、57 次，总计 `2×32×2=128`。这也说明同一次对照可以固定不均衡路由，先把算子差异与布局变化分开。

### 设备任务与执行区间

两种形状、两个 rank 的 active iteration 都观察到下列设备任务。表中五段来自本次 W4A8MXFP 的 MC2 分步调用。普通 MC2 的 W8A8 默认局部融合采用另一组条件。

目标源码的 W4A8MXFP+SiLU 生产 MLP 同样先执行 GMM1，再执行 SwiGLU/量化和 GMM2；其中 GMM1 与激活、量化的单算子分支要求 SiTU 等额外条件，本次 SiLU 不触发。这里仍使用 MC2 分步调用作为对照，没有覆盖生产 prepare／finalize、完整 wrapper 或其他分支。[固定量化实现与来源](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/README.md#源码归属)

| 本次 MC2 分步调用 | 本次 CANN MegaMoE |
| --- | --- |
| `MoeDistributeDispatchV3` | `MegaMoe` |
| `aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul` | 同一个融合任务内，外部 trace 不展开内部阶段 |
| `SwigluGroupQuant` | 同上 |
| 第二个 GroupedMatmul | 同上 |
| `MoeDistributeCombineV3` | 同上 |

<!-- DETAILS: 源码与 Trace 中不同接口层的名称 -->

名称还需按层对齐：Python 调用的是 `npu_moe_distribute_dispatch_v2/combine_v2`，Host trace 记录 `aclnnMoeDistributeDispatchV4/CombineV4`，设备任务名则带 V3。它们属于不同接口层，不能仅凭设备矩形的名字反推 Python 配置。

<!-- /DETAILS -->

![A5 实测事件复绘：MC2 与 CANN MegaMoE 的两个 rank 使用同一时间比例，各行独立归零，保留实际 Stream 61](../dist/assets/a5-mc2-megamoe-measured.svg)

先看同一张图里的四行。它们选取每个源 rank 32 个 Token、第二个 active iteration，全部保留实际 `Stream 61`。MC2 两卡各有五个外部任务，MegaMoE 两卡各有一个；颜色区分通信、计算和融合任务，条宽来自保存的设备事件，没有为短任务拉长条宽。四行各自以首任务为零，统一使用 0～900 µs 比例，便于比较本地执行过程；这些零点并不表示同一时刻。[双 rank 事件与配对依据](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/results/a5-moe-rank-comparison.json)

图中最明显的变化是五个外部任务合成了一个。另一个容易被单 rank 图掩盖的现象是：MC2 的 rank 0 有明显间隙，rank 1 的 Dispatch、Combine 区间却较长。rank 0 上普通 MC2 从第一个任务开始到最后一个任务结束的时间为 449.64 µs，五个任务在同一条流上依次执行，时长加起来为 42.87 µs。中间还剩 `449.64−42.87=406.77 µs`。这段差额只说明该轨道没有记录到归属本轮的任务。若拿 449.64 µs 和 32.52 µs 的融合任务直接相除，就把所有未归因的间隔也算进了对比。还要核对 Host 提交、其他轨道和对端进度，才能判断哪段时间花在等待上。这是一组带 profiling 的执行快照，不是延迟中位数或已对齐时钟的跨 rank 时间线。[原 rank 0 精确数据](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/results/a5-moe-swimlane.json)

另在采集外预热，按 MC2→MegaMoE→MegaMoE→MC2 顺序取样，每种方式各 20 个 NPU event 区间，得到以下中位数：

| 每 rank 输入行数 | rank | MC2 区间 / µs | MegaMoE 区间 / µs |
| --- | --- | --- | --- |
| 8 | 0 | 702.99 | 169.75 |
| 8 | 1 | 708.32 | 178.91 |
| 32 | 0 | 770.40 | 160.30 |
| 32 | 1 | 776.58 | 170.31 |

两个 NPU event 之间包含 Python 函数提交的整条算子链，也可能包含设备等待 Host 提交后续任务或等待其他 rank 通信的时间。它反映这组固定小输入的 eager 执行区间。实验独占这两张设备，同机其他卡仍有服务。大矩阵、graph replay、其他量化或完整模型都需要重新对照。

### 同一轮的双 rank 对照

双 rank 对照取同次实验的每 rank 32 行输入，按 `wiki/MC2/tokens32/iteration2` 和 `wiki/MegaMoe/tokens32/iteration2` 配对。这里沿用正确性校验的权重、输入与不均衡路由。

本组 Level0 导出没有独立的 HCCL 收发轨道、`communication.json` 或可用的集体通信序号。配对依据是同一双进程 job、实现、形状、显式迭代标签及一致的调用顺序；随后在各自文件内沿精确 flow ID 找到设备任务。MC2 与 MegaMoE 各自创建通信组，不能把两条实现的相似编号当成同一个 communicator，也不能把某个 flow ID 当作跨 rank 的消息 ID。[双 rank 原始任务、窗口与正确性记录](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/results/a5-moe-rank-comparison.json)

先看 MC2。两卡都是 Dispatch、GMM1、SwiGLU/量化、GMM2、Combine 五个外部设备任务，实际记录在 `Stream 61` 上。任务序列相同，不表示每段耗时、提交间隙或有效专家任务数相同。

<!-- DETAILS: 查看 MC2 两个 rank 的原生 Perfetto 截图 -->

![MC2 · rank 0：tokens32/iteration2 的 Host 提交与五个关联设备任务](../dist/assets/profile-a5-mc2-rank0.png)

![MC2 · rank 1：按 flow 定位同一 iteration2 的设备窗口，保留五个任务](../dist/assets/profile-a5-mc2-rank1.png)

<!-- /DETAILS -->

再看 CANN MegaMoE。两卡各观测到一个外部 `MegaMoe` 任务；这确认了本次调用的融合边界，内部 Dispatch、矩阵与向量计算、回传怎样交错，仍没有从这一级采样展开。

<!-- DETAILS: 查看 CANN MegaMoE 两个 rank 的原生 Perfetto 截图 -->

![CANN MegaMoE · rank 0：tokens32/iteration2 的单个融合设备任务](../dist/assets/profile-a5-megamoe-rank0.png)

![CANN MegaMoE · rank 1：通过 flow 关联同一 iteration2 的融合设备任务](../dist/assets/profile-a5-megamoe-rank1.png)

<!-- /DETAILS -->

| 同一 iteration2 的记录 | rank | 本 rank 专家任务数 | 外部设备任务数 | 关联设备首尾跨度 |
| --- | --- | --- | --- | --- |
| MC2 | 0 | 71 | 5 | 449.64 µs |
| MC2 | 1 | 57 | 5 | 870.36 µs |
| CANN MegaMoE | 0 | 71 | 1 | 32.52 µs |
| CANN MegaMoE | 1 | 57 | 1 | 299.76 µs |

<!-- DETAILS: 复算专家任务数、矩阵形状和接收容量 -->

71 与 57 是 token-expert assignment 数。rank 0 的四位本地专家分别收到 `[15,18,24,14]`，rank 1 为 `[14,15,13,15]`，满足 `71+57=2×32×2=128`。普通 MC2 把这些计数作为 `group_list` 传给两次 grouped GEMM。以 rank 0 第一个专家为例，GMM1 对 15 个有效行做 `[15,1024] × [1024,2048] → [15,2048]`，2048 列包含 gate 与 up 两部分。SwiGLU/量化生成 1024 列供 GMM2 使用，最终仍产生 15 行 1024 维的专家贡献。这里写的是有效计算形状，量化权重和尺度采用脚本中各算子需要的存储布局。[MC2 分步调用及对应的权重](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/a5-moe.py#L86-L225)

本次脚本为 MegaMoE 配置每 rank 32 个原始输入行和 128 个接收行的上限。后者按两个源各 32 行、每行至多两份送到同一目标 rank 预留，实际收到的仍是 71、57。两条实现最终按各自的原始输入行归还 `[32,1024]`，脚本在同一源 rank 上比较输出。[输入和接收容量的配置](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/a5-moe.py#L106-L128)

<!-- /DETAILS -->

表中的设备跨度来自单次采集。NPU event 表取多次执行区间的中位数。rank 0 的 32.52 µs 不能代表整个 EP 组。rank 1 的 Dispatch、Combine 区间较长，区间内包含通信和内部同步。本采集缺少每条 peer 消息、发送数据就绪和后续算子等待输入之间的完整因果链，因此对端迟到、链路慢和本卡专家计算慢均待核实。这些数值不用于计算稳态或服务级加速比。

<!-- DETAILS: 采集限制：Host 与设备窗口、flow 归属及未归因任务 -->

这里还有一个定位问题：rank 1 的 Host scope 与其关联设备任务在原始导出轴上相距较远，不能只放大 Host 范围、再把落在范围外的设备任务删掉。图中 rank 1 展示的是精确 flow 找到的设备窗口；rank 0 则保留能同时看到提交与设备链的窗口。各图分别缩放，左边缘对应的时刻不同。这份采集缺少足够的时钟校准信息，无法用 Host 与 Device 的时间差计算派发延迟。[真实截图来源与选中设备窗口](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/results/a5-moe-profiling-screenshots.json)

完整采集还含未归到 active scope 的设备任务。图中只统计经 flow 归属到 iteration2 的任务，留白的原因仍待核实。A5 上的 W4A8MXFP CANN 采集只记录到 `MegaMoe` 的外部设备任务。自定义 W8A8 模拟中的 AIV/AIC flag 关系来自对应内核源码。

<!-- /DETAILS -->

### 同一条 MC2 算子链，从 eager 改成图回放后变了什么？

前面的实验比较 MC2 与 MegaMoE 两种实现。这里固定使用 MC2、同一份 W4A8MXFP 权重、输入和专家路由，只把逐次调用改成已捕获图的回放。两张 A5 每卡输入 32 个 Token，`H=1024`、专家中间宽度 1024，八个专家、TopK=2，总计 128 次专家任务；这次分布为 rank 0 的 60 次与 rank 1 的 68 次。

两个 rank 的首次回放，以及计时与 profiling 完成后的复查，都与自身 eager 输出精确一致，专家任务计数正确，输入与输出缓冲地址不变。每个 rank 按 eager→replay→replay→eager 运行两轮，每组运行都先预热，再采样 30 次，因此每种模式各有 120 个无 profiler 样本。

| rank | eager 的本地 NPU event 中位数 | replay 的本地 NPU event 中位数 | Host 提交中位数：eager → replay |
| --- | --- | --- | --- |
| 0 | 842.36 µs | 65.54 µs | 770.7 → 17.8 µs |
| 1 | 813.88 µs | 54.50 µs | 779.7 → 21.5 µs |

Host 计时从开始提交到提交返回，NPU event 区间还可能包含提交间隙和等待通信的时间。在这组每卡 32 行的输入上，图回放缩短了 Host 提交时间。表中的区间不能用来计算专家矩阵乘的速度或完整模型的吞吐。

![同一组 MC2 算子的 eager 与图回放：两个 rank 的真实 Host 提交与设备轨道；完整活动窗口使用同一比例，回放细节另行放大并标注比例。](../dist/assets/moe-graph-rank-streams.svg)

图保留各模式的完整活动采集窗口，每份包含三次执行。eager 的五个外部算子任务出现在 Stream 61；回放窗口另出现 Stream 61 的图执行、完成等待，以及 Stream 26 上的计算与通知。这些轨道均来自 profiler 导出。导出文件没有单列 MC2 内部的 HCCL 流。

回放的 profiler 导出报出 ACL→NPU flow 关联失败：文件保留设备任务，却缺少相应 Host 起点，重复回放还复用了部分 ID。因此无法逐一确定 Host 的 iteration 2 对应哪些设备任务，也无法从图中判断跨 rank 的等待关系。捕获记录、实际调用的对象与输出校验仍可确认图回放成功。图中 profiling 时长也不替代上表的独立计时。[结果、原始样本与关联限制](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/profiling-ab/results/moe-graph-ab.json)

这次重跑还把 custom OPP 路径设置移到了 Python 启动前：首次进入 eager 检查时报出 SwiGLU 量化输出必须为 HIF8 的错误；脚本、权重和算子文件保持相同，在启动 Python 进程前设置匹配的 custom OPP 路径，随后两卡检查通过。这里只改变了该实验进程的环境，未更换 dtype。对照支持注册时机这个解释，失败进程没有留下实际加载库的直接记录。[环境修正与文件校验](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/profiling-ab/results/moe-preflight.json)

设备仍有既存的 `81AF8009` UB 总线告警，本次没有隔离它的影响。实验也没有运行 Scheduler、完整 ModelRunnerV2、Attention 或跨 DP 的整模型调度，不能据此宣布完整模型的 `FULL_DECODE_ONLY` 或服务性能已经验证。[脚本与复现条件](https://github.com/Tflowers-0129/inference-wiki/tree/main/experiments/profiling-ab)

<!-- DETAILS: 实操命令：在 Linux 解析并查看原始 Trace -->

### 在 Linux 上解析并查看 Trace

本次已在服务器的 Linux aarch64 上运行 Perfetto Trace Processor，读取真实 `trace_view.json` 并执行 SQL；随后通过 SSH 转发，把服务器本地解析器接到浏览器 Perfetto UI，实际展开了 Host 线程和 Ascend Hardware 的 stream 泳道。Linux 无桌面也能完成解析，不要求先安装 GUI。官方工具提供 Linux arm64 预编译版本；本次服务器直连二进制下载失败，采用本地下载、核对 SHA256 后传入的方式。[官方下载脚本](https://raw.githubusercontent.com/google/perfetto/main/tools/trace_processor) · [命令行接口](https://perfetto.dev/docs/reference/trace-processor-cli)

把 `TRACE_FILE` 换成自己的文件，已验证的解析与服务命令为：

```sh
TRACE_FILE=/path/to/ASCEND_PROFILER_OUTPUT/trace_view.json
./trace_processor_shell_linux_arm64 query "$TRACE_FILE" \
  'SELECT count(*) AS slice_count FROM slice'
./trace_processor_shell_linux_arm64 server http \
  --ip-address 127.0.0.1 --port 9001 "$TRACE_FILE"
```

本地另开终端运行 `ssh -N -L 9001:127.0.0.1:9001 <SSH别名>`，打开 Perfetto UI，选择匹配版本及“YES, use loaded trace”，即可使用远端解析结果。服务只监听 loopback。小 trace 也可以直接在浏览器打开本地文件；Perfetto 本地查看默认不上传 trace。[远端解析与大 trace](https://perfetto.dev/docs/visualization/large-traces) · [本地数据处理说明](https://perfetto.dev/docs/getting-started/system-tracing)

查看时先定位实验的 `record_function` 范围，再沿原始 flow ID 关联外部调用与设备任务，检查 active iteration 与预热是否混入。前面 MC2/MegaMoE 对照的八份 trace 都能导入 Perfetto，但均出现 flow 的 enclosing-slice 告警；原始导出中也存在 Host→Device 终点早于起点数微秒的情况。因此保留原始 JSON 关联，细粒度派发延迟暂不从这组时间差计算。设备内部阶段或跨 rank 等待，还需要更细的采样及独立时钟校验。

需要 Ascend 专项分析时，MindStudio Insight 提供 Linux x86_64、aarch64 GUI 包；无桌面服务器需配合桌面转发或 VNC。保留完整 `*_ascend_pt` 目录，既可看 Timeline，也保留算子和通信分析所需的 CSV／JSON；只拿走一张截图会丢掉这些证据。[Linux 安装条件](https://msinsight.readthedocs.io/zh-cn/26.1.0/zh/install_guide/mindstudio_insight_install_guide.html) · [采集目录导入](https://www.hiascend.com/doc_center/source/en/mindstudio/830/GUI_baseddevelopmenttool/MindStudioInsight/Insight_userguide_0032.html)

<!-- /DETAILS -->

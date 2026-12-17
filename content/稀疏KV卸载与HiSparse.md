# 稀疏 KV：从 Decode Offload 到 HiSparse

假设这一轮只用历史位置 5、9、13、20 来算 Attention。下一轮换了一组位置，被跳过的历史还得找得回来。设备没空间存下所有历史时，可以把完整的主 KV 放在主机内存（Host），每轮只把需要的数据搬到设备（Device）。这就是下面要看的 Decode Offload。[KV Cache：从计算原理到系统设计](KV缓存布局与递归状态.md)

DeepSeek-V3.2 用 Lightning Indexer 选位置，选出的清单称为 TopK。清单里的 13 是请求里的位置。要知道实际从哪儿读，还得先看设备上有没有这一行的有效副本。没有的话，先找到主机上的那一行，把它搬过来。跟着 13 走一遍，再看 HiSparse 怎样利用设备空闲的空间，让一部分历史继续留在卡上。[换一组命中条件，查看实际读取地址](#offload-lab) · [跟两条 query 等同一行](#hisparse-shared-miss)

主 KV 在 Host，设备会不会得先把它全部搬回来，才能知道哪些值得读？DeepSeek-V3.2 为每个位置另外准备了一条较小的索引 Key。当前要算输出的那一行称作 query。Indexer 先用这行对应的索引查询向量和设备上的索引 Key 打分，交出位置清单。主 Attention 再按清单读真正的主 KV。这样依然要保留和查询索引历史，省下的是把未选中主 KV 搬到设备的工作。[Indexer 打分和选取](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/inference/model.py#L435)

地址算例把选择上限缩成 4，方便看清位置 13 怎样走到 Attention。容量算例用模型配置里的 2048。TopK 是上限，若总共只有 23 个可见位置，就不可能选出 2048 个不同的有效位置。[DeepSeek-V3.2 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json)

> 本章用缓存算例解释取数与等待过程。图和泳道都是教学示意，横轴不表示实测时间。初版、A3、A5 和社区 HiSparse 各有自己的实现和接入条件。

为便于读图，本章把物理页展平成按 Token 排列的表：“一行 KV”表示一个历史位置保存的主 KV 向量，行号以这份向量为单位，不是字节地址。Host 和设备是两份存储，行号要分别计算。物理页（block/page）把多行放在一起分配，`block_size` 表示每页能容纳多少个历史位置。

## TopK 是 2048，为什么还要保存完整历史？

TopK 每轮都可能改变。即使本轮只读 2048 行，下一轮仍可能选中其他历史位置，因此主 KV 要保留完整历史。

Decode Offload 初版把完整 Main MLA KV 放在 TP 组共享的 Host pool，把 Indexer 的完整 K/scale 缓存留在设备。设备还保留一个固定大小的主 KV 工作集：最近搬过且仍有效的行可以继续使用，不必每轮重搬。

Main MLA KV 保存的是压缩向量（latent）与 RoPE 部分，不是普通 MHA 的完整 K、V 两份。源码中即使有 `k_cache`、`v_cache` 这样的变量名，也要按实际张量拆分理解。 [初版框架与张量组织](https://github.com/vllm-project/vllm-ascend/pull/13026/files)

![Host 保留完整主 KV，设备保留索引与工作集；选中位置还要转换成实际读取位置](../dist/assets/offload-address-spaces.svg)

例如下面的 BF16 算例，每轮选中的 2048 行如果全部不在设备工作集中，每个 TP rank 在这一层为一行 query 搬回的主 KV 就有 2.25 MiB。命中越多，需要搬运的数据就越少。耗时还取决于小块复制的启动开销、地址准备和同步。

<!-- DETAILS: 容量复算：选中行、设备工作集与有效载荷 -->

假设一层主 KV 的 latent 为 512 维、RoPE 为 64 维，均用 BF16，单行有效载荷为：

```text
每行 Main MLA KV = (512 + 64) × 2 = 1152 B
K = 2048，全部 miss：2048 × 1152 = 2.25 MiB
C = 4096，Device 工作集：4096 × 1152 = 4.5 MiB
```

**2.25 MiB 是单个 TP rank 在一层中为一行 query 搬回的 KV 数据量**，只计算未命中的 KV，未计入索引、描述符、对齐和其他缓冲。假设命中率为 80%，需要搬回的数据约为 0.45 MiB。小块复制仍有启动开销，时延还取决于地址准备和同步。

<!-- /DETAILS -->

设备暂存空间还随 query 行数分配。MTP 会让一条请求带来多行 query，所以不能只用请求数乘上单行工作集容量。卸载后，完整 Host 历史与设备上的完整 Indexer 缓存仍随序列增长。 [分配与描述符实现](https://github.com/vllm-project/vllm-ascend/pull/13026/files)

<!-- DETAILS: 暂存容量和搬运参数缓冲 -->

初版用 `R=min(max_num_batched_tokens, max_num_seqs×(1+num_speculative_tokens))` 算最多需要几行 query 的工作集。假设每批最多 16 个 Token、4 条请求，每条可再验证 2 个候选。每条最多带来 `1+2=3` 行，所以 `R=min(16,4×3)=12`。沿用上面的每行 4.5 MiB，单 rank 单层就要为工作集留 `12×4.5=54 MiB`。即便这次只来了一个 query，预留容量也不会随之降到 4.5 MiB。[query 上限](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L329-L343) · [工作集分配](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L66-L117)

还要给设备一份复制清单。每缺一行，latent 和 RoPE 要各搬一段。每段记录 Host 源地址 8 B、设备目标地址 8 B 和长度 4 B，两段一共 `2×(8+8+4)=40 B`，整张清单另有一个 4 B 的有效段数。按每行 query 最多选 `K=2048` 个位置，清单的最大容量为 `40×R×K+4=40×12×2048+4=983,044 B`。[参数缓冲的字段与大小](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L568-L620)

如果这批只有两行主 KV 没命中，清单里只用到 4 段，真正取回的主 KV 只有 `2×1152=2304 B`。初版常规规划分支的 `copy_` 仍会把整块参数缓冲送到设备。跨层 `skip_topk` 分支可以复用上一层的描述符并调整基址。读 Trace 时要把传清单和取 KV 分开，不能把 2304 B 当成整个过程的传输量。[常规传参和跨层复用](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L895-L976)

<!-- /DETAILS -->

## 一轮 Decode 的 TopK 解析与 KV 回填

一轮 Decode 既要保存当前新算出的 KV，也要找到本层 Attention 选中的历史。PreAttention 先生成当前 Token 的 latent/RoPE，TP0 将它们写入共享 Host pool；Indexer 再根据设备上的索引历史给出本层 TopK。初版随后把选择结果交给 CPU 检查缓存。 [Attention 及 manager 调用链](https://github.com/vllm-project/vllm-ascend/pull/13026/files)

```text
设备 Indexer 选出 TopK
  → 把 TopK、请求和前缀信息送到 CPU
  → CPU 检查缓存，决定缺少的行放到哪里
  → 把源地址、目标地址和长度送回设备
  → TP 同步，确认当前新 KV 已写好
  → 搬回缺少的 KV，并给出设备读取位置
  → Sparse Attention 读取设备工作集
```

CPU 使用 LRU 管理工作集，也就是优先替换较久未用的内容。它先检查选中位置是否仍缓存在当前 query 行对应的工作集中；没命中时才选择可替换位置。对每个未命中的位置，CPU 还要查这条请求的块表，才能算出 Host 上的源地址。

看一个缩小的例子。设备工作集能放 6 行 KV，本轮选 4 行。源码把工作集里的存储位置称为 **slot**，这里直接用行号表示，从 0 开始数。假设工作集当前存着 `[2,5,9,11,18,21]`，也就是第 0 行存请求中位置 2 的 KV，第 1 行存位置 5 的 KV，依此类推。按上次使用的时间，第 0 行最久没用，第 5 行最近才用过。请求没有改变，所有条目都属于稳定前缀。

本轮选择 `[5,9,13,20]`。如果直接替换最久没用的两行，就会选到第 0、1 行，恰好覆盖本轮还要读的位置 5。CPU 先保护第 1、2 行，里面是位置 5、9 的 KV。剩下的行里，第 0、3 行最久没用，分别留给位置 13、20。此时只确定了要写到哪里，设备里的数据还没变。[保护命中的行并选择替换位置](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload.cpp#L77-L175)

现在取地址实验室里的 Host 页表 `[7,3,8,5,9,6]`，每页 4 行，页表下标从 0 数起。只查没命中的两行。

| 逻辑位置 | 查 Host 页表 | Host 的源行号 | 设备工作集的目标行号 |
| --- | --- | --- | --- |
| 13 | `13÷4=3 余 1`，页表下标 3 指向块 5 | `5×4+1=21` | 0，覆盖旧的 2 |
| 20 | `20÷4=5 余 0`，页表下标 5 指向块 6 | `6×4+0=24` | 3，覆盖旧的 11 |

**Host 的行号 21 和工作集里的 21 有什么关系？** Host 第 21 行存的是逻辑位置 13，工作集最后一行存的是逻辑位置 21。把 Host 第 21 行复制到工作集第 0 行，最后一行不会变。复制完成后，按工作集行号从小到大看，内容是 `[13,5,9,20,18,21]`。Attention 按 `[1,2,0,3]` 的顺序读这些行，就能按 TopK 原有顺序取回位置 5、9、13、20 的 KV。

<!-- DETAILS: 从位置 13 跟到 C++ 地址、设备复制与 Attention 的实参 -->

沿初版纯 Decode、需要重新规划的分支看。`exec_kv()` 把本轮新 KV 交给 `offload_new_kv()` 保存。拿到 TopK 后，`_execute_sparse_flash_attention_process()` 先过滤不可见位置，再把选择结果、稳定前缀长度和块表传进 `manager.onload_topk_kv()`。[保存当前 KV](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/attention/sfa_kv_offload.py#L297-L321) · [过滤 TopK 和调入工作集](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/attention/sfa_kv_offload.py#L383-L448)

`_onload_topk_kv_cpu()` 先调 C++ 的 `lru_resident_compact()`，查出设备上缺少位置 13、20 的 KV，并选定工作集第 0、3 行，再调 `compute_lru_resident_addrs()` 换算字节地址。假设只有一行 query，沿用 BF16 的 512 维 latent 和 64 维 RoPE。位置 13 的 latent 从 Host 对应缓冲的起点加 `21×1024=21,504 B` 处读 1024 B，RoPE 从另一份缓冲起点加 `21×128=2688 B` 处读 128 B。两段分别写到设备上对应缓冲区的第 0 行。[CPU 两次调用](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L1017-L1059) · [两份基址、段长和有效段数](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload.cpp#L293-L328)

图模式把这段 CPU 工作作为 Host 回调排到计算流上。参数送回设备后，若 TP 大于 1，各 rank 通过一次小规模广播确认 TP0 已写回新的 KV，再由 `offload.sparse_copy()` 执行取数。`DeviceOperator.execute_sparse_flash_attention_process()` 接到的是设备工作集和 `resident_slot_indices`，索引数组的第三项是 0，告诉算子去工作集第 0 行读位置 13 的 KV。[回调、广播和复制](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L950-L979) · [Attention 实参](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/attention/sfa_kv_offload.py#L425-L450)

<!-- /DETAILS -->

<!-- OFFLOAD_LAB -->

**试一试。** 如果下一轮仍选 `[5,9,13,20]`，请求没变，这四个位置仍属于稳定前缀，且工作集没有被改动，需要从 Host 搬几行？

<!-- DETAILS: 核对答案 -->

零行。上一轮搬回的 13、20 仍在工作集里，5、9 也在。Attention 可以用这四个位置在设备上的副本。接下来要检查的是，哪些情况下同一个逻辑位置的副本会失效。

<!-- /DETAILS -->

### 请求没变，命中的 KV 为什么仍会失效？

缓存命中还必须意味着内容没变。初版为每层、每条 query 行保存映射：这行换了请求，旧映射就清空。MTP 的临时后缀也可能被重写，即使逻辑位置相同，也不能复用上一次候选的 KV。

源码用 `stable_prefix_len=actual_seq_len−当前 query span` 确定稳定前缀，并使工作集中位于该边界及之后的条目失效。否则“命中”会读到旧内容。 [请求归属与稳定前缀失效](https://github.com/vllm-project/vllm-ascend/pull/13026/files)

沿用上轮结束时的六行工作集 `[13,5,9,20,18,21]`。假设当前总长为 23，这次一起验证末尾 3 个位置，稳定前缀长度就是 `23−3=20`，只覆盖位置 0～19。先删除位置 20、21 的旧映射，工作集的有效内容变为 `[13,5,9,空,18,空]`。如果本轮仍选 `[5,9,13,20]`，前三行可以沿用，20 要从本轮已更新的 Host 历史搬回。上一次也选过 20，但候选内容可能已经换了。在这个教学算例里，只改变稳定前缀的长度，同一组 TopK 就要多搬一行。

**第 3、5 行已经空了，为什么还要用第 4 行存位置 20 的 KV？** 在[地址实验室](#offload-lab)保持「初版」，切换「再次选择」和「验证 3 个位置」。这两次都从第一轮刚搬完的工作集出发，选中的位置也相同。前者四行全命中。后者要用 `block_table[5]×4=24` 找到 Host 上位置 20 的最新 KV，再按上一轮留下的顺序选一行来存。

初版 C++ 维护两个数组。`slot_to_token_row[0]=13` 表示工作集第 0 行存的是位置 13 的 KV。`lru_slots_row[0]=4` 表示需要替换时先检查第 4 行。下面看第二个数组是怎样排出来的。

| 第一轮结束时各行的状态 | 按检查顺序记下的行号 | 原因 |
| --- | --- | --- |
| 这次没选中，也没被替换 | 4、5 | 仍保存位置 18、21 的 KV，下次先检查这两行 |
| 刚分配给未命中的位置 | 0、3 | 这一轮要写入 13、20 |
| 这次选中并命中 | 1、2 | 它们保留了 5、9 |

下一轮验证时，检查顺序仍是 `[4,5,0,3,1,2]`。删除位置 20、21 的映射后，第 3、5 行虽然空了，却没有排到最前面。第 0、1、2 行命中，不能覆盖。跳过这三行，剩下的顺序就是 4、5、3。只缺一行，所以第 4 行里位置 18 的 KV 会被替换。复制完成后，工作集变成 `[13,5,9,空,20,空]`，Attention 按 `[1,2,0,4]` 读取。这是初版 C++ 的遍历规则，其他缓存策略可以优先选空行。[检查顺序、映射失效、选择要替换的行和写回](https://github.com/vllm-project/vllm-ascend/blob/528276dc/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload.cpp#L114-L174)

Graph 模式可以通过当前计算流上的 Host callback 执行 LRU，但仍要先得到 TopK，再规划、复制，最后运行 Attention。跨层 `skip_topk` 可以复用描述符并调整基址，省去部分索引准备；这本身不证明搬运已经与其他层计算重叠。

### Prefill 按层换入完整历史

Prefill 和稀疏 Decode 需要的数据不同。按层卸载的 Prefill 会换入该层完整历史，用少量设备缓冲轮转；稀疏 Decode 只换入本轮选中的行。

Prefill 一层通常有较多计算，可以尝试同时搬下一层。Decode 则要等本层刚生成的 TopK 才知道搬什么，不能直接套用相同的重叠安排。总体卸载方案分别设计这两部分。 [Layerwise Prefill 与 sparse Decode 方案](https://github.com/vllm-project/vllm/issues/48203)

### PD 交接中主 KV 与 Indexer 的去向

初版正常卸载时，D 不保留完整的设备主 KV。因此 P→D 交接要把主 KV 送进 D 的 Host pool，同时让完整 Indexer 缓存在 D 的设备上可用。仅把传输目的指针由设备改成 Host，还不能说明交接完成：布局、交接信息、完成事件和缓存保留条件都要相互匹配。

初版支持范围是 DSA/SFA、PD 分离的 Decode、TP 及对应 Runner 路径。`keep_device_kv_cache` 保留完整设备主 KV 的分支用于调试，不能用它证明正常卸载节省了多少设备容量。部署时还要按目标版本确认 P→D connector 的实际实现、布局和完成事件。 [初版支持边界](https://github.com/vllm-project/vllm-ascend/pull/13026)

## A3 如何在 CPU 上规划、在设备上搬运和计算？

初版先把缺少的 KV 搬完，再单独运行稀疏 Attention（SFA）。A3 用同一个算子 `npu_fused_sparse_attention_overlap` 读取未命中的行、更新设备工作集并计算 Attention。算子内部按流水方式执行这些操作。

这项融合没有取消 CPU 缓存管理。完整 KV 仍在共享 Host 内存，CPU 仍负责规划；设备算子接过规划结果，再取数据和计算。 [A3 融合实现](https://github.com/vllm-project/vllm-ascend/pull/14957)

TopK 等信息先送到 TP0 的 CPU。C++ planner 检查缓存并写出紧凑计划，放进可映射的 CPU membership 缓冲。设备算子按计划从共享 Host KV 读取缺少的行，填入 selection 缓冲；当前新 KV 则直接从计算结果写入 selection。这里的 selection 就是该路径供 Attention 读取的设备工作集。 [A3 实现与算子说明](https://github.com/vllm-project/vllm-ascend/pull/14957/files)

![A3 graph decode 的计划流、新 KV 写回流、Host planner 与 TP 计算流依赖；横轴不代表实测时长](../dist/assets/offload-a3-streams.svg)

图中展示的是启用 fused overlap 的 Decode 分支。该分支使用已捕获的图，本轮不含 Prefill。除了计算流，TP0 还用两条独立的执行流。写回流把新 KV 复制到 Host。计划流等 TopK 算好后，把结果传给 CPU 制订取数计划，再将当前 KV 的写入位置传回设备，在 TP 组内广播计划信息。

跟一行 query 看两处等待。假设当前 Token 在位置 22，本层选中 `[5,9,13,22]`，设备工作集已有 5、9，缺少位置 13 的 KV。22 的 KV 刚从设备上的当前输入算出。TP0 的写回流等 `current_kv_ready`，开始把 22 的 KV 存入完整 Host 历史。另一条计划流等 `plan_inputs_ready`，拿到 TopK 后提交 CPU planner。即使 22 已经写回，只要 CPU 还没确定每行 KV 从哪里取、写到哪里，计算流就不能启动融合算子。[写回流的触发条件](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L1087-L1116) · [收集 TopK、运行 planner、广播](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L1420-L1441)

反过来，若先拿到计划而 22 仍在写回，计算流已经可以做什么？它先等计划流，按计划给出的行号，把设备上位置 22 的 KV 直接写入 selection，再启动融合算子。于是 5、9 从工作集取，13 从 Host 历史取，22 使用刚写进 selection 的当前 KV。22 无须先走一趟“设备 → Host → 设备”才能参与本层计算。融合算子之后，TP0 的计算流还要等写回流才能继续，保证 22 留在 Host 供后续轮次查找。源码用 `wait_stream` 在设备流上建立依赖；它本身没有测量 Python 调用阻塞了多久。这里跟的是纯 Decode 的图分支，eager 的同步安排另有实现。[当前 KV 注入与写回等待](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L1538-L1556) · [注入、融合算子与返回顺序](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/attention/sfa_kv_offload.py#L989-L999)

把这两条依赖放回 A3 代码。图捕获时，`exec_kv() → offload_new_kv()` 安排写回。稍后 `_execute_sparse_flash_attention_process()` 在 `use_fused_overlap` 分支进入 `_execute_fused_overlap_offload_decode()`。下面从上到下是调用顺序，计划流和写回流上的任务可以晚些完成。[写回入口](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/attention/sfa_kv_offload.py#L346-L373) · [选择融合分支](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/attention/sfa_kv_offload.py#L1034-L1047) · [从准备计划到返回](https://github.com/vllm-project/vllm-ascend/blob/4819f6b7/vllm_ascend/attention/sfa_kv_offload.py#L943-L999)

```text
prepare_fused_overlap_external_plan()  在计划流安排规划和广播
inject_current_kv_into_selection()     计算流拿到目标行号后写入位置 22 的 KV
fused_op()                             用 5、9、13、22 做 Attention
wait_for_current_kv_writeback()        TP0 计算流等写回流
```

计算流要等多久？下面用假设的时间单位演示。位置 22 的 KV 在时刻 0 就绪，计算流在时刻 4 拿到目标行号。写入 selection 和融合计算共需 3 个时间单位，所以计算流在时刻 7 检查写回是否完成。若写回在时刻 5 就结束了，计算流可以直接继续。若写回到时刻 10 才结束，计算流就要等 `10−7=3` 个时间单位。两次都执行了 `wait_stream`，只有后一次延长了这段计算流。

图中的广播只传计划信息，并帮助各 rank 确认数据已可见，不是把完整 KV 在 TP ranks 间做 All-to-All。各 rank 共用 Host KV 视图，但各有自己的设备计算和 selection 缓冲。

现有材料没有可复用的 A3 实测 Trace。这张图只说明哪些步骤可以并行、哪些步骤必须等待，不表示已隐藏了多少时间。

## A5 的 Indexer + Manage 与 Copy + SFA

A5 尝试把两处工作分别融合。第一处是 Lightning Indexer + Manage：设备选出 TopK 后，继续检查命中、分配缓存位置并生成复制计划。第二处是 Copy + SFA：按计划搬运 C8 主 KV，并计算 Attention。

这两项仍是待合入的独立算子，框架与整模型接入尚未完成，不能把图理解成已经可直接运行的整条路径。 [Indexer + Manage 实现](https://github.com/vllm-project/vllm-ascend/pull/18383) · [Copy + SFA 实现](https://github.com/vllm-project/vllm-ascend/pull/18490)

![A5 的两个独立算子分别负责缓存规划和搬运计算。图中展示每路 query 的 TopK、同一请求需搬回的行，以及 Copy-SFA 的两条执行分支。框架接入仍待完成。](../dist/assets/offload-a5-fusion.svg)

### 逐 query 的 TopK 与请求级搬运计划

MTP 会让一条请求有多路 query，每路有自己的 TopK。同一历史位置可能被多路同时选中：Attention 要保留各路的选择顺序，复制时却只需搬一次。

<!-- DETAILS: 接口对照：每路 Attention 索引与每请求复制计划 -->

| 元数据 | 含义 | 交给哪一步使用 |
| --- | --- | --- |
| `cache_slots_pool` | 记录已缓存的源 token 与 HBM 中存储位置的对应关系，供后续步骤复用 | 后续步骤的缓存管理 |
| `topk_src_ids / topk_dst_slots` | 每路 query 选中的源 token 编号和设备缓存中对应的行号 | 每路 Attention |
| `topk_miss_counts` | 每路 TopK 列表开头连续未命中的项数 | 本路 query 读取 KV |
| `miss_src_ids / miss_dst_slots / miss_counts` | 每条请求的复制计划。稳态时合并各路 query 未命中的行并去重，首次卸载时按计划填充前缀缓存 | 复制 KV |

<!-- /DETAILS -->

稳态时，两路 query 如果分别缺 `[10,14]` 和 `[14,18]`，合并去重后只需搬 `[10,14,18]` 三行，这就是请求级 miss union。两路 Attention 仍各自引用需要的行。

首次进入卸载则不同。`request_state=-2` 会生成一份复制计划，用 C 行 KV 初始化前缀缓存，可能包含本轮 TopK 之外的行。因此实际复制不能始终按“本轮缺几行”理解。LI+Manage 只生成映射和计划，KV 由下游复制；上面的三行是教学算例。 [LI+Manage 的算子接口](https://github.com/vllm-project/vllm-ascend/pull/18383/files)

### Copy + SFA 如何按每个请求的搬运量选择分支？

Copy-SFA 根据本批每个请求的计划复制行数选择执行分支。所有请求都不超过 512 行时，Attention 取数时直接读取 DRAM 中缺少的行，参与计算后写入 HBM，供以后复用。

只要有一个请求超过 512 行，就先完成请求级 Scatter Copy，等各核同步后再做 SFA。两个分支都在同一个 MIX kernel 内，设备可以直接读取计数并选择分支，无需把计数传回 CPU。稳态时，判断的计数对应去重后的 miss union。 [Copy-SFA 算子实现](https://github.com/vllm-project/vllm-ascend/pull/18490/files)

比较 512 这个阈值时，每个请求单独计数。假设一个稳态 batch 有两条请求，两边去重后各缺 260 行。总数虽为 520，但 `max(260,260)=260`，仍可在计算时直接从 DRAM 读取未命中的行。若同样的 520 行按 `[513,7]` 分给两条请求，最大值变成 513，整批先 Scatter Copy、同步，再算 Attention。首次进入卸载时，要看初始化缓存时计划复制多少行。例如一条请求需要先复制 1024 行，即使当前 query 只选中少数几行未缓存的 KV，这一批仍走先复制的分支。这里按两项独立算子的接口推演，未跑整模型。[首次填充前缀缓存的计划](https://github.com/vllm-project/vllm-ascend/pull/18383/files) · [分支选择](https://github.com/vllm-project/vllm-ascend/pull/18490/files)

<!-- DETAILS: C8 行宽与 DRAM 输入类型 -->

C8 有效行宽为 `512×FP8 + 64×BF16 + 4×FP32 = 656 B`，内部缓冲对齐后为 672 B，两个数的口径不同。测试用带 DRAM backing 的 NPU tensor 表示 `dram_kv_bytes`，不能直接接普通 CPU tensor。

<!-- /DETAILS -->

### Tail 的存放与可见范围

请求末尾还在变化的一段 KV 称为 tail。LI+Manage 把连续 tail 放在前缀缓存预算之后，由上层写入和维护；它不进入持久 prefix pool，也不进入 miss-copy plan。Copy-SFA 则必须明确能读到哪些 tail 位置。

要把两项 PR 接入同一个框架，除了核对每个请求的 miss 张量维度，还要确认上层写入 tail 的位置都在 Copy-SFA 的可读范围内。

LI+Manage 源码已经按 tail 长度安排连续位置，但部分说明仍保留旧的固定 256 与取模规则。接入时要核对配对源码，不能沿用旧说明来决定 tail 写到哪里、Attention 能读哪些位置。 [LI+Manage 的当前改动](https://github.com/vllm-project/vllm-ascend/pull/18383/files)

## A5 算子段的测量条件与结果

把复制与 Attention 合到一个算子里，并不保证每种负载都会更快。Copy-SFA 作者报告了下面两组对照，条件相同：950、MTP3、上下文 65536、cache budget 12288。

| 每请求 miss | Batch | Split Copy+SFA | Fused Copy+SFA | Split / Fused |
| --- | --- | --- | --- | --- |
| 100 | 1 | 79.629 µs | 86.070 µs | 约 0.925× |
| 100 | 32 | 421.410 µs | 352.642 µs | 约 1.195× |

这是 PR 作者的算子段测量，不是本项目实测。batch=1 的这一项融合后更慢，batch=32 的这一项更快。结果只覆盖被测 Copy/SFA 内核，不能换算成整模型、TPOT 或服务吞吐收益。 [原始性能表与条件](https://github.com/vllm-project/vllm-ascend/pull/18490)

LI+Manage 的说明还把“融合总时延减 LI 时延”列为管理开销。这个差值可以为负，但不表示 CPU 或 NPU 管理任务花了负时间。比较时应保留 batch、MTP query 数、精度、命中情况、计时起止，以及是否计入缓冲恢复。 [LI+Manage 测量说明](https://github.com/vllm-project/vllm-ascend/pull/18383/files)

卸载可以让设备装下更多请求，同时也可能增加单请求等待搬运的时间。容量扩大与时延下降要分别验证，最终吞吐还受并发、调度和其他模型层影响。没有整模型或服务端测量时，结论止于被测算子段。

## HiSparse 的动态驻留与缓存分工

前面的卸载路线固定把完整主 KV 放在 Host，设备只留 Indexer 和工作集。即使低负载时 HBM 还有空间，请求也仍走这条取数路径；Prefill 与 Decode 的主 KV 也缺少统一的驻留管理。 [问题与适配动机](https://github.com/vllm-project/vllm-ascend/issues/19293)

HiSparse 允许根据容量决定主 KV 放在哪里。设备空间充足时，主 KV 页可以继续留在设备；压力增大时，先保证 Host 副本安全，再让部分设备页可被回收。

完整历史仍要保留，但“某页属于这条请求”和“这一刻它还在设备上”由不同信息记录。下面四个名字分别表示这套管理中的缓存用途。 [社区 HiSparse 设计](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md)

| 名称 | 保存什么 | 由谁管理 |
| --- | --- | --- |
| Source | 主 KV 的完整历史，以及每个前缀对应的 Host 块 | 独立 CPU block pool 与 Source 管理 |
| Resident | Device 上仍然存在的主 KV 页 | Resident 管理与 Coordinator |
| Hot | 设备为每条请求分配的缓存，接收选中但不在 Resident 中的行 | Hot 管理与设备 resolver |
| Index | Indexer 的历史 K cache | 普通 Device KV group 的对应职责 |

设备侧的 Resident、Hot、Index 由 HMA 管理容量；Host 上 Source 的 CPU 块池独立管理。所以不能说所有缓存都由 HMA 持有。Indexer 的完整历史也仍在设备上，HiSparse 没有同时提供它的卸载机制。 [社区设计与管理边界](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md)

## Resident 页的写回、Unpin 与复用

![HiSparse 四类缓存与 Resident 页生命周期：Host 安全副本完成后才可 unpin，实际复用后才失去驻留](../dist/assets/hisparse-page-lifecycle.svg)

刚写好的 Resident 页包含最新 KV，Host 副本尚未完成，状态叫 dirty。复制到 Host 完成后变为 clean，但设备上的页仍然存在。

只有容量策略允许，Coordinator 才对已封存（sealed）且有安全副本的页解除分配引用，这一步叫 unpin，表示块池可以把它分给别的用途。**unpin 不会立刻抹掉内容：只要物理块还没实际复用，旧 KV 仍可读取。** [Coordinator 与页状态](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py)

在地址实验室选 HiSparse，固定 `[1,2,6,10,14,17,20,21]` 这八个历史位置。逻辑页 0 已写回 Host，设备物理块 7 已经 unpin。只要块 7 还留着原内容，位置 1、2 就仍能直接读设备行 `7×4+1=29`、`7×4+2=30`。此时总共只有 10、14 需要搬回。

把同一轮的起始条件改为“已分给其他用途”。块池重新分配物理块 7 时，`_on_block_reused()` 调用 `_lose_page()` 移除旧的驻留记录，Worker 随后收到驻留变化。TopK 一项没变，Hot 初始仍只有位置 6。再查 1、2 时只能从 Host 搬回，因此本轮要搬 `[1,2,10,14]` 四行。恰巧本例的 Host 源页也是 7，Host 行 29、30 仍可读；同号设备块已经属于别的用途。[Coordinator 的驻留管理](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py)

社区实现会保留末尾仍可能变化的两页 KV（active tail）。回收其余页时，除了检查剩余容量，还要考虑 Hot 需要的空间和请求准入条件。成功分配 Hot 后，才可以解除已封存且已完成写回的 Resident 页的分配引用。 [分配、转换与尾页约束](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py)

为什么还剩空闲块就要准备 Hot？沿一个已进入服务、还没有 Hot 的请求跟两轮。假设只有一个 Resident 组和一个 Hot 组，设备共享池有 100 个物理块，给这条请求建 Hot 需要 6 块。按所查 Coordinator 的公式，转换水位是 `max(6,100//10)=10` 块。每条请求还有自己的准入窗口，也就是调度器准入时为它预计要同时占用的 Resident 块数，假设本例上限为 8。这样即使池里还有空间，长 Prefill 也不会一直占住超出窗口的历史页。[水位从哪里来](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py#L154-L169) · [各请求的窗口判断](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py#L327-L344)

| 本轮检查时池中空闲块 | 请求已占的 Resident 块 | `update_residency()` 的决定 |
| --- | --- | --- |
| 10 | 6 | 正好等于水位，也尚未用满 8 块。本轮继续保留 Resident，无需申请 Hot |
| 9 | 6 | 低于水位，调用 `require_hot()` 标记下一次分配需要 Hot |
| 12 | 8 | 池里仍高于水位，但请求已用满窗口，同样标记需要 Hot |

接着看第二行。标记写入时，空闲数仍是 9。假定下一次调度能满足本次分配，本轮新增位置也能放在已有尾页里，其他请求都没改变池中占用。块池给 Hot 分 6 块后，空闲数先变成 `9−6=3`。这时设备才有地方接收从 Host 取回的 KV。若六个 Resident 页中，前四页都已封存、完成写回，且仅由这条请求持有分配引用，Coordinator 就可以逐页 unpin；最后两页仍属 active tail。空闲队列于是有 `3+4=7` 块，那四页中的内容要等实际复用才失去驻留。若某页尚在写回，就还不能把它计入这四块。[这一轮发出 Hot 请求](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py#L409-L437) · [下一轮分配 Hot](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/core/single_type_kv_cache_manager.py#L2395-L2428) · [记录 Hot 已分配的块](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/core/single_type_kv_cache_manager.py#L2452-L2467) · [已写回页与末两页的条件](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py#L346-L377) · [归还到空闲队列的条件](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/core/block_pool.py#L748-L767)

<!-- DETAILS: 驻留变化怎样交给 Worker -->

哪些页仍在设备上，称为 residency。它的变化和普通块表追加分开传递：`take_residency_updates()` 取出 `SparseKVResidencyUpdate(pages, block_ids)`，原块表仍只追加，不重写已有条目。早期 RFC 的字段表不能直接当作这一实现的接口。 [Residency 更新结构](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/types.py)

<!-- /DETAILS -->

### D 侧导入目标：Resident 或 Host

PD 交接时，D 先决定收到的完整前缀放在哪里。社区 HiSparse 的 NIXL 方案中，设备池装得下就直接写 Resident；装不下时，如果 Host Source 容量和设备固定工作集空间足够，可以选择 Host。

选择 Host 后，数据先经过 D 的有限设备暂存池，再拷入已注册 Host 内存；马上要用的页还会写到相应 Resident。准入重试保留原先选择，进入 Decode 后两条路径都由同一个 resolver 查找数据。 [NIXL 导入路径设计](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md#L149-L161)

在社区 NIXL 路径上，Coordinator 用 `_pending_imports` 记录仍在进行的 Host 导入。连接器结束后，`finish_host_import()` 会取走在途记录，只有导入成功时才调用 `complete_host_import()` 标记已导入的完整页，并安排末页恢复。Indexer 历史仍由 NIXL 交接到设备组。

用 5 个 Token、每页 2 个位置算一次，逻辑页 0、1 各有两个位置，页 2 只有位置 4。存在 Resident 管理器时，`num_pages=5//2=2`，因此 `valid_pages={0,1}`，`ready_prefix_pages=2`。那位置 4 怎么办？源码另用 `(5−1)//2=2` 找到最后一个有效 Token 所在的页，安排恢复到设备。若导入失败，就不能沿这条成功路径发布这些页。[在途标记、完整页计数与末页恢复](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/coordinator.py#L539-L565)

这里是社区设计与源码行为。本项目 A5 Mooncake 实验使用普通 FullAttention，只实测了设备到设备交接，不能代替这条 Host 导入路径的验证。 [Indexer 的 NIXL 去向](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md#L163-L175) · [PD 分离系统与 KV 生命周期](PD分离系统与KV生命周期.md)

Ascend 的 Mooncake 路线则有另一组已合入的实现。看一个固定的拉取单测：P 使用 DCP2 分片，D 使用 HiSparse 且 PCP、DCP 均为 1。5 个 prompt Token 每页放 2 个，占 3 页。主 KV 的逻辑页 0、2 在 P rank 0，页 1 在 P rank 1；到了 D，要按逻辑顺序写进 Host Source 块 `[9,2,11]`。D 完全未命中时，得找两个 P rank 才能拼齐主 KV。Indexer 在 P 有副本，D 只找其中一份，把三页写入本地 Indexer 块 `[25,21,27]`。[主 KV 与 Indexer 的测试布局](https://github.com/vllm-project/vllm-ascend/blob/651910ae74/tests/ut/kv_offload/mooncake_v2/test_p_dcp_d_hisparse.py#L79-L111)

如果 D 已命中前两页，还差位置 4。现在只向持有逻辑页 2 的 P rank 0 拉取主 KV，写入 D Host 块 11；Indexer 也只补最后一页，保留已命中的内容。这个尾页虽然只有一个有效位置，Host Source 仍要覆盖它，连接器因此在 HiSparse 分支保留最后一个 prompt 位置。单测用内存复制逐字节核对数据、来源数和完成通知。真实部署要求两端块长与 D 的 Host Source 页长相符，采用 MooncakeConnectorV2 的 MemFabric Pull。[逐字节断言](https://github.com/vllm-project/vllm-ascend/blob/651910ae74/tests/ut/kv_offload/mooncake_v2/test_p_dcp_d_hisparse.py#L273-L309) · [已合入的 P-DCP 拉取与尾页处理](https://github.com/vllm-project/vllm-ascend/pull/24103) · [部署条件](https://github.com/vllm-project/vllm-ascend/blob/651910ae74/docs/source/user_guide/feature_guide/hisparse.md#prefill-dcp-with-hisparse-on-decode)

另一种配置在两端开启 `use_layerwise`。D 先公布 Host Source 和设备 Indexer 的目标地址，P 每层就绪后把该层有效行写过去，等待 WRITE 完成才允许复用 P 端存放这些行的缓冲区。D 收到完成通知后才继续。此路径要求 eager Prefill、两端 TP 相同且 PP、PCP、DCP 均为 1。上段允许 P 开 DCP 的条件只属于拉取模式。[逐层推送的合入实现](https://github.com/vllm-project/vllm-ascend/pull/23495) · [两种传输配置的边界](https://github.com/vllm-project/vllm-ascend/blob/651910ae74/docs/source/user_guide/feature_guide/hisparse.md#constraints-and-limitations)

## HiSparse 的 TopK 解析与逐层回填

CPU 上的 Coordinator 决定页何时保留、写回和回收；每轮 TopK 到实际地址的转换，则由设备上的 resolver 完成。resolver 就是按缓存映射查找每个选中位置的那一步，不需要每个 Token 都把 TopK 回传 CPU。 [运行时设计](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md)

查找顺序是：先看该页是否仍在 Resident，再看该行是否已在 Hot；两处都没有，才从 Host Source 搬回。resolver 生成要复制的行与目标位置，由 gather 执行搬运，再把设备地址按原 TopK 顺序交给 Attention。 [Index Group](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/attention/backends/mla/index_group.py) · [Runtime](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py)

<!-- DETAILS: TopK 查找与回填的调用入口 -->

以同一个索引组的 leader 为例，调用方把 Indexer 选好的逻辑位置交给 `HiSparseMLAIndexGroup.convert_logical_to_physical_topk()`。它委托本层缓存的 `swap_in()` 完成转换。对于设备上缺少的行，Runtime 一边把 Host 源行号和设备目标行号配对交给 gather，一边为调用方备好最终的 `physical_topk_indices`。这两份数据去向不同：gather 用配对搬数据，Attention 要按原 TopK 顺序用返回的索引读数据。

为什么已经算出设备行号，还要等一次？`wait_for_staged_swap()` 向当前计算流提交一条等待本层复制完成的指令，随后 `swap_in()` 才把设备索引交还调用方。这样后续排到计算流里的 Attention 才会在拷贝之后读。提交等待指令后，Host 上的调用可以先返回，这时设备可能还在搬数据。若后端要求，同时返回的 `valid_topk_counts` 则告诉它每行有几个有效索引。[从逻辑 TopK 进入缓存转换](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/attention/backends/mla/index_group.py#L222-L249) · [事件与返回值](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L1086-L1089) · [按需返回计数](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L1127-L1137)

<!-- /DETAILS -->

![HiSparse 的 leader/follower 共享索引：本层 gather 后才能 Attention，同时允许后续层预取；Host Source 是内存而非执行线程](../dist/assets/hisparse-streams.svg)

多层可以共用同一组索引。产生索引的层称为 leader，沿用索引的后续层称为 follower。复制流先等 TopK 生成，再解析地址，依次为 leader 和 follower 搬 KV，每搬好一层就记录该层的完成事件。

计算流只在使用某层 KV 前等待该层的事件。因此，本层必须先查地址、搬数据、再算 Attention，但这不等于整轮没有重叠：搬后续层的 KV 可以与前一层计算同时进行。各层共用索引，不共用 KV 内容。

### Attention 索引与 gather 计划的张量形状

把播放器切回“已解除分配引用，块里仍有原 KV”。这条请求有 23 行历史，每页 4 行。看选中的逻辑位置 10，它不在 Resident，也不在 Hot，需要从 Source 搬回。查 Source 块表得到 Host 第 `8×4+2=34` 行，resolver 为它安排设备第 101 行。

本轮八个选择中，五个直接读 Resident，一个命中 Hot，只有位置 10、14 两行需要搬回。Attention 仍按原选择顺序读取，不按数据来源重新排序。 [Runtime 的 resolver 参数](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L942-L1012)

<!-- DETAILS: 复算八个 TopK 的地址与输出张量 -->

Source 块表为 `[7,3,8,5,9,6]`。Resident 逻辑页 0、4、5 分别位于物理块 7、2、9，Hot 已保存逻辑位置 6，对应设备位置 100。TopK 为 `[1,2,6,10,14,17,20,21]`。位置 10 从 Host 行 34 搬到 101，位置 14 从 Host 行 22 搬到 102，最终 Attention 读取 `[29,30,100,101,102,9,36,37]`。

本例中，Attention 缓存的块轴步幅等于每页的行数，因此设备物理行号可以直接作为 Attention 索引。实际运行时，resolver 还要读取 Attention 缓存的块轴步幅。

共享 index group 预分配下面的输出缓冲，均用 `int32`。设调用中有 `R` 行 query、TopK 宽度为 `K`，runtime 从共享缓冲截取对应的 `R` 行。

| 字段 | 本轮形状 | 本例内容及用途 |
| --- | --- | --- |
| `physical_topk_indices` | `[R,K]` | 8 个设备索引按 TopK 原顺序交给 Attention |
| `valid_topk_counts` | `[R]` | 需要计数的后端可取 8，用于区分有效索引与填充 |
| `swap_host_physical_rows`、`swap_device_physical_rows` | 各 `[R,K]` | gather 读取两个有效配对，34→101 与 22→102 |
| `swap_counts` | `[R]` | 2，这一行复制计划中有效的地址对数 |

计划张量按最大宽度分配，gather 只读取计数范围内的有效配对。同一请求的多条 query 会共同保护本步选中的行；若多条 query 都需要从 Source 搬回同一行，可以共用一个回填位置，Attention 仍各自保留引用。

follower 复用同一组索引和复制计划，但每层搬的是自己在 Host 上的 KV，并各自记录完成事件。 [共享缓冲的形状与 dtype](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L648-L662) · [gather 与逐层事件](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L1014-L1073) · [多 query 约束](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md)

<!-- /DETAILS -->

<a id="hisparse-shared-miss"></a>

下一轮有两条 query，都想读同一行，还会搬两次吗？保留上例的请求和 Source 页表。上一轮已经回填完，Hot 中有 `6→100、10→101、14→102`。假设这些历史行稳定、没有被替换，页 4 仍驻留在块 2。现在对同一请求做投机验证，两条 query 分别选 `[10,11,14,17]` 和 `[11,14,17,10]`。两个顺序分别属于两条评分行，即使选到了相同位置，Attention 也要各自按原序读。

| 逻辑位置 | 本次解析 | 两条 query 最终能用的地址 |
| --- | --- | --- |
| 10、14 | 查到既有 Hot 映射 | 101、102，都不用搬 |
| 17 | 逻辑页 4 仍驻留 | `2×4+1=9`，直接读 |
| 11 | 两条 query 在同一请求中都缺这行，合并到一次回填 | Source 页 2 的块号为 8，Host 行号为 `8×4+3=35`。假设选中 Hot 中空闲的第 103 行，就从第 35 行复制到第 103 行 |

![两条 query 都需要从 Host 取回同一行，复制计划只记录一次，每层仍要搬本层 KV 并等待本层事件。图中不按时长绘制。](../dist/assets/hisparse-two-query-events.svg)

所以每层只需搬回一行 KV。两条 query 交给 Attention 的索引分别是 `[101,103,102,9]` 和 `[103,102,9,101]`。若有两层共用这组索引，并走为 follower 预取的 Decode 分支，复制流用同一组行号搬**两层各自的** KV：leader 搬自己的一行后记录本层事件，follower 再搬自己的一行并记录另一个事件。leader 可以在自己的事件就绪后读 103；follower 必须等自己的事件。下一轮若 11 仍有效、仍在 Hot，再选它时两层都无需为这一行从 Host 搬数据。若 Hot 第 103 行已被其他历史占用，就要重新查映射，安排搬回缺少的 KV。此时不能再把行号 103 直接交给 Attention。这里的物理行号是教学取值。真机上第二层的复制能否与第一层计算重叠，要看两条流的实际事件。[同一请求多 query 的联合查找](https://github.com/vllm-project/vllm/blob/70cb50da/docs/design/hisparse.md#L133-L148) · [按层搬运、记录与等待](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L1053-L1089)

到底省掉了哪次搬运？假设每层一行的载荷都是 1152 B。如果不去重，两条 query 各自从 Host 取两层就要搬 `2×2×1152=4608 B`。同一请求内的重复读取合并后，从 Host 搬的是 `1×2×1152=2304 B`。两层使用相同的源行号 35、目标行号 103，但会加上各自的层基址，第二层仍要搬自己的 1152 B。这里只统计位置 11 的 KV 数据量。

再用假设的时间单位看第二层等多久。第一层的复制在时刻 3 完成，复制流随即搬第二层，到时刻 7 才完成。计算流在时刻 3 开始第一层计算。若时刻 5 就需要读第二层的第 103 行，`wait_for_staged_swap()` 会让计算流再等 2 个时间单位。如果到时刻 8 才需要读这一行，就不用等。让第二层提早取数的前提是它与第一层共享选择结果，而且走到了 Decode 预取分支。需要等第二层自己算出 TopK 的情形，不能沿用这个排法。[复制流逐层记录事件、计算流逐层等事件](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/runtime.py#L1065-L1090)

## Ascend 适配与融合算子的接入边界

移植到 Ascend，首先要让这套流程能使用目标设备的内存注册、缓存算子、格式视图、进程间事件和 DMA。Scheduler、Coordinator 以及 KV 的归属和回收策略可以继续沿用社区实现。

社区已合入平台后端接口：`Platform.get_hisparse_backend_cls()` 选择后端，`HiSparseBackend` 提供上述设备相关能力。 [后端抽象源码](https://github.com/vllm-project/vllm/blob/70cb50da/vllm/v1/hisparse/backend.py) · [平台抽象合入记录](https://github.com/vllm-project/vllm/pull/62592)

Ascend 主线已经接入这条路径。后端基础 PR 在 Ascend 950 的 ModelRunnerV2 上把设备能力接到社区接口：设备 resolver 先把选中的位置分成 Resident、Hot 和待回填三类，gather 再从映射的 Host 内存读取设备上缺少的行，写入 Hot，现有 SFA 继续按物理索引读取。套回前面的八个位置，resolver 给出的两对地址是 34→101、22→102。只有 gather 执行完，本层才能用 101 和 102 对应的 KV 做 Attention。该合入点支持 BF16 或原生 E4M3FN C8，并要求按 TP rank 设置私有 Host 池和启用 Host 镜像。[后端基础的合入记录](https://github.com/vllm-project/vllm-ascend/pull/20926) · [该合入点的使用条件](https://github.com/vllm-project/vllm-ascend/blob/4b3bd7ebe510/docs/source/user_guide/feature_guide/hisparse.md#constraints-and-limitations) · [resolver 的输出和 gather 的输入](https://github.com/vllm-project/vllm-ascend/blob/4b3bd7ebe510/vllm_ascend/hisparse/cache_ops.py)

后续主线还为 A2/A3 增加了 INT8 C8 路径，使用对应架构的 resolver。其 Main KV 包含 INT8 内容、BF16 RoPE 和 FP32 尺度，Indexer 另用 INT8 内容和 FP16 尺度。950 保留 BF16 或 E4M3FN C8 的选择。对于单实例，还可按请求做 PCP 分片；做下面的跨实例拉取时，HiSparse D 要保持 PCP、DCP 均为 1。设备类型、缓存格式和是否跨实例须一起核对。[后续主线的模型、格式与并行范围](https://github.com/vllm-project/vllm-ascend/blob/651910ae74/docs/source/user_guide/feature_guide/hisparse.md#usage-scenarios)

另一个仍在评审的适配保留社区的地址解析、换入和预取顺序，针对 Ascend 处理打包 KV 的视图、工作区和 C8 路径。例如它先绑定生成索引的 leader，再把这一组的 resolver 工作区交给后续层使用。这条 PR 的配置和验证记录应按它自己的提交查看，本项目未实测该组合。[评审中的适配](https://github.com/vllm-project/vllm-ascend/pull/19109) · [该分支的工作区与 Host pool](https://github.com/vllm-project/vllm-ascend/blob/b32088ea/vllm_ascend/distributed/kv_transfer/hisparse/backend.py#L18-L74)

### 连续前缀边界，为什么不能直接替代 Resident 页表？

A5 的 LI+Manage / Copy-SFA 用一个连续边界区分 Host 历史前缀和设备 tail。但 HiSparse 的设备页可以不连续：页 0 还在，页 1、2、3 已被复用，页 4、5 又作为 tail 保留。仅凭前缀长度无法判断哪些中间页仍然驻留。

要接入这条融合路线，算子必须识别页级 Resident 映射，对每个 TopK 先查 Resident，再查 Hot，最后才从 Source 取。连续 tail 的快捷处理仍可保留，却不能代替中间离散页的判断。这项融合适配仍处于设计阶段。 [融合适配提议](https://github.com/vllm-project/vllm-ascend/issues/19293)

<!-- DETAILS: 接入检查：已有社区流程与后续融合改动 -->

| 要核对的事项 | 初版适配沿用的社区机制 | 融合适配需要确认的问题 |
| --- | --- | --- |
| 页的归属与回收 | 复用 Source/Resident/Hot 与 Coordinator | 设备看到的 residency 更新与复用失效一致 |
| TopK 解析 | resolver 产生物理索引与 compact plan | LI+Manage 是否接收离散 Resident 页表 |
| miss 数据就绪 | 每层 gather 完成后记录就绪事件 | 融合算子如何从 Source、Hot、Resident 取数，何时报告完成 |
| Prefill 历史 | Runtime 的历史 staging 路径 | 怎样把 Prefill 所缺的历史从 Host 复制到设备。Decode 的 TopK 只覆盖本轮选中的位置 |
| MTP 与 tail | 社区请求、有效范围和索引组流程 | 如何保护多条 query 合起来选中的行，何时让临时后缀失效，tail 存在哪里、如何回滚 |

<!-- /DETAILS -->

用融合算子替换 `gather()` 时，需要逐项核对源地址和目标地址，并确定 Attention 何时可以读取、缓存何时可以回收。Prefill 还要读取历史 chunk，所需数据与 Decode TopK 不同；原来只面向 PD 分离 Decode 的实现，必须补上这部分。 [融合与 Prefill 适配提议](https://github.com/vllm-project/vllm-ascend/issues/19293)

## 采集 Decode Trace 时要对齐的事件

本章泳道只说明先后关系。要判断是否缩短一轮 Decode，比较时应固定模型、上下文、batch、MTP、精度、缓存命中和执行模式。采集至少要看清：何时选出历史，何时知道地址，何时搬完，以及 Attention 等待了多久。

<!-- DETAILS: 各路线需要关联的具体事件 -->

- 初版：Indexer 完成、TopK D2H、CPU LRU callback、描述符 H2D、miss copy、SFA；TP0 新 KV D2H 与 TP 同步另外标出。
- A3：计划流、新 KV 写回流、Host planner、scatter 当前 KV、融合算子、最终 writeback wait。看到两条独立的执行流，仍要检查计算流是否在等它们。
- A5：LI+Manage、请求级 copy plan 计数、融合 copy-SFA 的分支、当前 tail 写入。首次填充缓存时看计划复制的行数，稳态时看同一请求未命中行的并集（miss union）。只统计单条 query 的未命中数，无法解释为什么触发阈值。
- HiSparse：residency 更新、resolver、各层 gather-ready、compute wait、Source miss；同时记下 Resident/Hot 命中以及 unpin 与实际 reuse 的时点。

<!-- /DETAILS -->

按 TP rank 记录相关执行流，检查哪项工作还没完成、哪项工作因此等待。例如后续层已提前搬运，但本层 SFA 仍在等数据，重叠收益可能发生在其他层。复制字节变少而等待未缩短时，还要检查地址准备、小块搬运、同步和算子内部选择。

报告时分开列算子段、单轮模型耗时、TPOT 和稳态吞吐。Decode Offload 已提供一条节省设备主 KV 容量的路径，社区 HiSparse 则进一步统一管理并按需保留设备页。是否采用融合实现，仍取决于配对实现的正确性和同条件测量。

## 实现边界与参考资料

下表的合入状态核对到 **2026-12-14**。社区的页生命周期按引入平台抽象时的代码讲解；Ascend 的基础后端、后续跨实例交接和独立算子分别列出。

<!-- DETAILS: 展开实现状态与社区资料 -->

| 材料 | 负责什么 | 公开状态 |
| --- | --- | --- |
| [RFC #48203](https://github.com/vllm-project/vllm/issues/48203) | Layerwise Prefill 与 sparse Decode 的总体方案 | RFC 已关闭，具体实现见下列 PR |
| [Ascend #13026](https://github.com/vllm-project/vllm-ascend/pull/13026) | Host 主 KV、Device 工作集、CPU LRU 与 SFA 接入 | 已合入 |
| [Ascend #14957](https://github.com/vllm-project/vllm-ascend/pull/14957) | A3 fused sparse attention overlap 与框架接入 | 已合入 |
| [Ascend #18383](https://github.com/vllm-project/vllm-ascend/pull/18383) | A5 量化 Lightning Indexer + cache manage | 未合入，独立算子 |
| [Ascend #18490](https://github.com/vllm-project/vllm-ascend/pull/18490) | A5 C8 miss copy + Sparse Flash Attention | 未合入，独立算子 |
| [vLLM #62592](https://github.com/vllm-project/vllm/pull/62592) | HiSparse 平台后端接口，供 Ascend 等平台实现设备相关操作 | 已合入 |
| [Ascend #19109](https://github.com/vllm-project/vllm-ascend/pull/19109) | Ascend HiSparse 后端与 Attention 适配 | 未合入，配对与验证仍在推进 |
| [Ascend #20926](https://github.com/vllm-project/vllm-ascend/pull/20926) | Ascend 950 后端、设备 resolver、Host 回填与 SFA 接入 | 已合入 |
| [Ascend #23495](https://github.com/vllm-project/vllm-ascend/pull/23495) | 卸载 Prefill 按层推送到 HiSparse Decode | 已合入，MemFabric Push |
| [Ascend #24103](https://github.com/vllm-project/vllm-ascend/pull/24103) | Prefill DCP 与 HiSparse Decode 的主 KV、Indexer 交接 | 已合入，MemFabric Pull |
| [Ascend RFC #19293](https://github.com/vllm-project/vllm-ascend/issues/19293) | 复用社区管理、接入已有融合算子的后续设计 | 讨论中 |

总体方案包括逐层卸载的 Prefill 和稀疏 Decode。Ascend 初版框架实现了其中的稀疏 Decode，主要用于 PD 分离的 D 节点。A3 的融合实现和社区 HiSparse 各有独立的实现记录。

初版框架 PR 自身没有引入完整 P→D connector，其 guide 中的连接器名称也不能在该合入点找到对应实现，不能将其中的启动示例视作已核验命令。部署前仍需在目标版本中核对实际使用的连接器。

<!-- /DETAILS -->

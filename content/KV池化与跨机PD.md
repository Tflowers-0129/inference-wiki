# KV 池化：单机混部与跨机 PD

你在编辑器里写 SQL，光标前的最后一行是 `WHERE latency_ms > 100`。编辑器发起一次代码补全。你把阈值改成 `500`，又触发一次补全。两次请求都发给同一个模型，第一次由机器 A 处理，第二次分到了机器 B。B 的显存里没有这段 SQL 的 KV，还得把整段输入再算一遍吗？

假设分词后，两次输入的前 128 个 token 完全相同，末尾的 `100` 和 `500` 各占一个 token。因果 Attention 在计算前 128 个位置时看不到后面的阈值。末尾的阈值改了，这段前缀的 KV 仍能复用。设每页正好放 128 个位置。如果 A 已经把这一页的 KV 存进共享池，B 就可以读回整页，只计算末尾的 `500`。

跟着第二次请求走一遍时，留意两个读 KV 的人。先是读入新请求的 P1 从池里找以前算过的前缀，再是负责生成的 D1 向 P1 取同一次请求的完整输入 KV。两次读取需要的数据范围不同。[在两次请求间切换，跟着 KV 找地址](#pool-walk) · [查到多少，何时能读](#pool-object-publication)

## 两个 Prefill 实例共用一个 KV 池

机器 A 运行 Prefill 实例 P0，机器 B 运行 Prefill 实例 P1。它们各用一张 NPU，计算输入 token 在各层 Attention 的 Key 和 Value，也就是 KV。计算使用卡上的显存（HBM）。A 和 B 还各自拿出一段主机内存（DRAM），注册到同一个 Mooncake Store，供两个实例保存和查找前缀 KV。

![P0 和 P1 各用一张卡计算，两台 P 机器各贡献一段主机 DRAM 给同一个 Mooncake Store。另有一台 Decode 机器运行 D0 和 D1。](../dist/assets/kv-pool-machines.svg)

假设 P0 算出的前缀 KV 保存在 A 贡献的内存段。P1 可以用相同前缀的对象键查到这个副本，再从 A 的主机内存复制到自己的显存。本例在池中只保存一份副本。 [Mooncake 内嵌客户端与共享内存段](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/docs/source/design/store/mooncake-store.md#L25-L43)

D0 和 D1 是另一台机器上的两个 Decode 实例，各用一张卡。它们从处理本次请求的 P 实例接收 KV，再生成补全内容。本例中，Decode 机器给 Store 贡献的容量为 0。

<!-- DETAILS: 两台机器怎样向同一个 Store 注册内存？ -->

P0 和 P1 的 Worker 各自通过 `AscendStoreConnector` 接入 Mooncake。两边的 `master_server_address` 指向同一个 Master，`global_segment_size` 都大于 0，各自向 Store 注册一段本机 DRAM。

假设 `mooncake_master` 运行在 A。Master 记录对象键和副本的位置。写入时，Store 可以选择 A 或 B 提供的内存段，因此 Master 的地址和 KV 的存放地址要分别查。 [Ascend 配置说明](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L145-L155) · [Worker 注册容量](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L550-L573) · [Master 的职责](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/docs/source/deployment/mooncake-store-deployment-guide.md#L5-L14)

<!-- /DETAILS -->

## 从第一次写入，到第二次命中

第一次请求记为 R1，输入以 `100` 结尾，由 P0 和 D0 处理。第二次请求 R2 以 `500` 结尾，由 P1 和 D1 处理。先看池中副本保存在 A 段的情况。

<!-- POOL_WALK -->

**R1 没有命中缓存。** P0 计算全部 129 个输入 token，把公共前缀的 KV 写进显存第 3 页，把 `100` 的 KV 写进第 4 页。接下来，有两项操作可以分别进行。

- 为了让后来的请求复用前缀，P0 把第 3 页复制到 A 的 DRAM。写入完成并成功提交后，Store 中的前缀块就可读了。这次复制从卡到本机内存，方向是 **D2H**（Device → Host）。第 4 页只有一个有效位置，本例按完整块保存，因此只向池中写入第 3 页。
- 为了生成当前补全，D0 需要这一条请求的全部输入 KV。假设 D0 本地也没有命中，它先分配自己的第 12、13 页，再从 P0 的第 3、4 页分别读入前缀和 `100` 的 KV。交接就绪后，D0 开始 Decode。这次是卡到卡的 **D2D**（Device → Device）。 [双连接器分工](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L245-L251) · [D 端分配与拉取](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1947-L2009)

**R2 在 P1 的显存中没有命中，却在共享池里找到了前 128 个 token 的 KV。** 此时数据仍在 A 的 DRAM。P1 在自己的卡上分配第 9 页，从 A 把这份 KV 读进来。这次是远端主机内存到设备的 **rH2D**（remote Host → Device）。P1 随后用 `500` 作为输入做前向，Attention 读取已载入的前缀，`500` 自己的 KV 写入第 10 页。 [查询与可复用长度](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L247-L325) · [Store 按地址读入](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L748-L767)

P1 读完后，A 段里的副本仍可供其他请求使用。P1 把数据从 A 的 DRAM 直接读入 B 的显存，无需再向 B 的 DRAM 写一份。D1 此时还没有 R2 的 KV。它从 P1 的第 9、10 页读到自己的第 20、21 页，然后接着生成。D0 不参与 R2 的交接。即使 P0 原来的显存页已被其他请求复用，P1 仍可从共享池取得这段前缀。 [完整块保存条件](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py#L1153-L1204) · [P 与 D 的页映射](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1013-L1064)

![池中副本在 A 段。P0 将公共前缀写入本机 DRAM，P1 从 A 读回前缀，D1 再从 P1 拉取 R2 的两页 KV。](../dist/assets/kv-pool-pd.svg)

上例中，P0 写本机内存，P1 跨机读取。把副本最初的存放位置改成 B，两次复制的方向就会对调。在播放器第 2 步和第 4 步切换存放位置，可以分别看到写入和读回的差别。

| 池中副本的位置 | R1：P0 写入公共前缀 | R2：P1 读回公共前缀 |
| --- | --- | --- |
| 机器 A 的 DRAM 段 | A 的 P0 显存 → A 的 DRAM，**D2H** | A 的 DRAM → B 的 P1 显存，**rH2D** |
| 机器 B 的 DRAM 段 | A 的 P0 显存 → B 的 DRAM，**D2rH** | B 的 DRAM → B 的 P1 显存，**H2D** |

两种配置都只保存一个池内副本。实际写入时，即使优先选本机，A 段空间不足也可能让 Store 选中 B 段。副本的位置直接影响 P0 的写入和 P1 的读回。R2 接下来仍由 D1 从 P1 的显存拉取 KV。 [Ascend 设置放置偏好](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L626-L631) · [Master 判断是否优先本机](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L5190-L5197) · [首选段分配失败后的尝试](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/include/allocation_strategy.h#L377-L435)

### 三个前缀块都在池里，为什么可能只命中一个？

把同一条 SQL 的公共上下文加长到 384 个 token，分成三个 128-token 的整块，最后再接一个阈值。按输入顺序把它们叫作**块 1、块 2、块 3**，位置从 0 数起。两条请求仍用同一个模型、同一套分词与缓存配置。先假设 P1 的显存没有本地命中。

只改位置 384 的阈值，前面三块的 token 和历史都相同。把块 1 的键简写成 `h1`，那么块 2 的哈希用 `h1` 和位置 128～255 的 token IDs 生成，块 3 又用块 2 的哈希和位置 256～383 的 IDs 生成。P1 查到三个完整块，可以读回 384 个位置，只算最后 1 个。现在把编辑点移到位置 128，例如把过滤条件里的一个列名换成另一个等长、也只占一个 token 的列名。块 2 的哈希随之改变。哪怕块 3 的文字逐字相同，它前面看到的 SQL 也变了，父哈希随之变化。假设池里只有 R1 的对象，这时 P1 只能沿用块 1，要从位置 128 重新计算 `385 − 128 = 257` 个位置。[完整块哈希的输入](https://github.com/vllm-project/vllm/blob/ba15685a/vllm/v1/core/kv_cache_utils.py#L703-L732)

还可能是内容没变，块却被淘汰了。回到只改末尾阈值的情况，假设 Store 对三把键返回「有、无、有」。普通稠密 Attention 的这条连续前缀查询走到块 2 就停下。块 3 的旧 KV 与当前输入相容，但 P1 没有位置 128～255 的历史，这次查询只能报回 128 个连续位置。按页读回一块，再从缺口开始算 257 个位置。如果前两块都在、只缺最后一块，命中就延伸到 256 个位置，还要算 129 个。这里限定为单卡、一个普通 Attention 缓存组；按边界保存的递归状态另有匹配规则。[连续命中的停止条件](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1251-L1285)

<!-- POOL_PREFIX -->

**试一试。** 三个块在池里都可读，P1 的本地显存已经有块 1，仍然只改最后的阈值。P1 可以略过多少位置的 Prefill？实际要从池里搬多少位置？

<!-- DETAILS: 沿调度器的两个计数核对 -->

整段可复用到位置 383，省去 384 个位置的 Prefill。本地已有 128 个位置，所以池里只需补 `384 − 128 = 256` 个，即块 2 和块 3。在这个成功命中的例子里，调度器的 `LoadSpec` 分别记下 `vllm_cached_tokens=128` 和 `kvpool_cached_tokens=384`，分配后把本次请求的目标页交给连接器。等两块都装好，P1 才能用位置 384 的阈值继续算。此后 D1 仍按自己缺少的范围向 P1 接手请求。[命中长度与分配差额](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L298-L337) · [分配后的本地块号](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L355-L389)

<!-- /DETAILS -->

<a id="pool-object-publication"></a>

P0 刚给第二块申请了 DRAM 地址，P1 能把它计入命中吗？沿用 385 个输入、三把前缀键的例子，单独追 `h2` 的一个 32 KiB 普通 KV 对象。限定 Mooncake Store 的一个内存副本，P1 本地无命中。设 `h1` 已可读，`h3` 以前已发布且仍可读，本轮 P0 正补回曾被淘汰的 `h2`。这样只改变第二块的状态，就能看出连续查询何时延长。

| P1 发起存在性查询时 | Master 对 h2 能返回什么 | R2 的连续命中与剩余输入 |
| --- | --- | --- |
| P0 已获写入空间，副本还在 PROCESSING | 键可有元数据，但没有完成且可用的副本，存在性返回假 | 只命中 h1，共 128；还要算 257 |
| P0 的写入收尾，成功调用 PutEnd，内存副本可用 | Master 把目标副本标记完成，查询 h2 返回真；h3 也可继续计入 | 这次查询命中 384；取回三块后只算最后 1 个输入 |
| 写入没有完成，写方对这唯一的在写副本成功执行 PutRevoke | 这个副本被移除，h2 无可读来源 | 仍只命中 128；不能直接跳去取 h3 |

![单内存副本场景。h2 写入完成或撤销后分别重新查询，得到的连续前缀可能是三块或一块。](../dist/assets/pool-object-publication.svg)

这里的两个命中数来自**两次查询时刻**。早先查到 128 的那次调度不会因为 P0 随后提交，就自动变成命中 384。查到 384 也只是取得可复用的前缀长度；按本例对象大小，P1 随后还要把 `3×32 KiB=96 KiB` 读进本地页，Worker 才有这三块数据可供前向使用。教材里的提交和撤销分别指 Store 的写操作，单次 HTTP 请求取消会怎样传递到 Store，要另查调用它的连接器。[创建写入中的内存副本](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/include/allocation_strategy.h#L377-L406) · [成功完成](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L5465-L5483) · [撤销在写副本](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L5728-L5798) · [存在性检查](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L2900-L2926) · [可读所需条件](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L4560-L4567)

回到 129 个输入的 R2，第一块存在池里，P1 本地一块也没有。在本例的普通缓存组中，P1 的 `get_num_new_matched_tokens()` 先记下 `LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=128, can_load=False)`。前两项给 Scheduler 算出还需从池里补的 128，第三项提醒 Worker 这次读取还没有获准发起。P1 为请求分到目标页后，`update_state_after_alloc()` 核对外部补量正好是 `128−0`，才把 `can_load` 切成真。Worker 的 `start_load_kv()` 检查这个开关：走异步配置时把请求送进接收队列，完成读回才可用这些数据计算末尾的 `500`。如果 R2 迟迟没有获准调度、下一次查询时对象又消失，连接器在重查前先删掉这条请求的旧 LoadSpec；本次未命中会返回零，不会把上一次的 128 当成可读数据。[创建及重查读取计划](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L263-L273) · [记录命中与准入初值](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L308-L341) · [分配后才放行](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L390-L405) · [Worker 检查开关并入队](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1384-L1426)


## 复用上一次请求的 KV，传递本次请求的 KV

R2 一共读了两次 KV，读取的范围不同。P1 从共享池取回 P0 为 R1 算过的公共前缀，省去重复的 Prefill。接下来 D1 要处理的是 R2，除了公共前缀，还需要 P1 刚为 `500` 算出的 KV。即使池中没有命中任何前缀，P 算完后仍要和 D 交接。本例按默认配置关闭了 D0、D1 的 Store 读写，两个 D 各自从对应的 P 拉取数据。 [连接器组合](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L245-L251) · [D 端独立开关](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1603-L1616)

| 部署 | 后来的请求怎样复用前缀 | 当前请求怎样从 Prefill 转入 Decode |
| --- | --- | --- |
| 单机混部，开共享池 | 本卡没命中，可以从 Store 读回 | 同一实例在自己的显存页上接着算 |
| 跨机 PD，只开直接交接 | 各实例可用自己的本地前缀缓存 | D 从选中的 P 接收自己缺的 KV |
| 跨机 PD，再开共享池 | P1 可读回 P0 存入共享池的前缀块 | D1 从 P1 接收本次请求缺少的 KV |

**试一试。** 关掉共享池，P1 和 D1 的本地缓存也都未命中。第二次请求的 P1 要计算多少个输入 Token？D1 还要接收几页？

<!-- DETAILS: 核对答案 -->

P1 要处理全部 129 个输入 Token。D1 仍需要从 P1 接收两页，第一页存公共前缀，第二页保存 `500` 的 KV。关掉池改变了 P1 能省掉多少输入计算，这个例子里 P 和 D 仍然分开，交接照常进行。

<!-- /DETAILS -->

在单机混部中，同一个实例可以用同一张卡完成一次请求的 Prefill 和 Decode。如果原先的显存页已被分配给其他数据，而前缀副本还在本机 DRAM，下一条请求依然能复用它。第一条请求保存前缀时执行 **D2H**，第二条请求复用时执行 **H2D**。 [混部部署示例](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L416-L477)

<!-- COLLAPSIBLE_FIGURE: 看单机混部时的写入和读回 -->
![原来的显存页已被复用，混部实例从本机 DRAM 读出前缀 KV，写入新分配的显存页。](../dist/assets/kv-pool-colocated.svg)

## P1 查到前缀之后，还要读回数据

查到 128 个 token 可以复用时，P1 得到的是命中长度。要让 Attention 能读第 9 页，还得分配显存、找到副本并完成复制。各实例有自己的调度器和 Worker，P0 和 P1 通过各自的客户端访问同一个 Store。

| 谁 | 在第二条请求里具体做什么 |
| --- | --- |
| P1 的 Scheduler（调度器） | 确认本地已命中的长度，向连接器询问还能复用多少，再为请求安排本地页。页号 9 属于 P1。 |
| P1 的 AscendStoreConnector、Worker 中的查询线程 | 在查询阶段组合前缀键，查 Store 中哪些块可用，向调度器返回命中长度。随后执行侧 Worker 按本地页表准备 K、V 的目标地址，向 Store 客户端发起 GET。 |
| Mooncake Store 的 Master 和提供内存的 Worker | Master 记录前缀块对应的键和副本所在的内存段。本例的副本在 A 段，KV 字节保存在 A 的 DRAM。 |
| Mooncake 的 Transfer Engine（传输引擎） | 客户端取得副本描述后提交 READ，传输引擎把 A 段的前缀 KV 复制到 B 上 P1 指定的显存地址。复制完成后，P1 才能使用这一页。 |

同一套部署里还有一条独立的调用路径。vLLM 的 **MultiConnector** 把两个连接器接到实例上。**AscendStoreConnector** 按对象键访问共享池，**MooncakeConnectorV1** 负责本次 PD 拉取，由 D 根据请求指定的 P 端点和源页号，将 KV 读入自己的目标页。第一条路径查找可供其他请求复用的前缀，第二条路径传输当前请求继续生成所需的 KV。两者都可以使用 Mooncake 传输数据。[调度器和 Worker 入口](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L190-L201) · [查询消息与键](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L59-L88) · [Store 的存在性查询](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L600-L631) · [客户端获取副本描述](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/real_client.cpp#L8764-L8778) · [传输引擎的地址与方向](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/transfer_task.cpp#L1219-L1242)

## 同一页 KV 在各台机器上的地址怎样算？

P1 用**对象键**查找副本，无需知道这页 KV 在 P0 的显存里曾经是哪一页。实际复制时，传输引擎才需要源地址和目标地址。取单层普通 Attention，每个实例用一张卡，关闭投机解码。显存页和共享缓存块都容纳 128 个 token，每个位置的 K 和 V 各有一个 64 维的 BF16 头。一个 K 页占 128 × 64 × 2 B = **16 KiB**，加上同样大小的 V 页共 **32 KiB**。各卡的 K、V 分开存放，各自的物理页连续排列。下表的页号取自前面的例子。

| 存放位置 | 这一页 K 的起始地址 | 这一页 V 的起始地址 |
| --- | --- | --- |
| A，P0，显存页 3 | P0 的 K 基址 + 3 × 16 KiB | P0 的 V 基址 + 3 × 16 KiB |
| 机器 A 贡献给 Store 的 DRAM 段 | 前缀副本在 A 段中的起始地址 s | s + 16 KiB |
| B，P1，显存页 9 | P1 的 K 基址 + 9 × 16 KiB | P1 的 V 基址 + 9 × 16 KiB |
| Decode 机，D1，显存页 20 | D1 的 K 基址 + 20 × 16 KiB | D1 的 V 基址 + 20 × 16 KiB |

如果 Store 最初选中 B 段，表中第二行就换成副本在 B 段的地址，P1 的目标仍是显存第 9 页。**P1 从池中读 32 KiB，D1 从 P1 读 64 KiB。** P1 只取一页公共前缀，D1 却要接收第 9、10 两页。本例的普通 Attention 路径按整页传输，即使第 10 页只有 `500` 这一个位置有效，也会复制整页。两页中的 129 个有效位置实际占 129 × 64 × 2 B × 2 = **33,024 B**。D1 按有效长度读取这些位置。 [Worker 按块表计算分量地址](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py#L477-L517) · [D 端按步幅组织整页 READ](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1013-L1064)

<!-- DETAILS: 对象键、PUT 和 GET 在源码中怎样对应 -->

两个 P 访问同一 Store，并使用相同的租户命名空间（本例沿用默认的 `tenant_id`）。普通完整块的哈希包含前一块的哈希、本块的 token IDs 和适用的额外信息，例如 cache salt。Ascend 还会在对象键中加入模型名、DCP、head/TP、PP、缓存组、缓存角色和缓存类型。两个请求能否匹配同一个键，取决于前缀 token 是否相同，以及模型、分片和缓存配置是否兼容。[Mooncake 租户配置](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L158-L160) · [vLLM 块哈希](https://github.com/vllm-project/vllm/blob/ba15685a/vllm/v1/core/kv_cache_utils.py#L703-L732) · [Ascend 对象键](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py#L118-L167)

本例的非逐层路径中，查询调用 `batch_is_exist`。存入时，客户端取得放置结果后用 WRITE 把 K、V 片段放到副本相应偏移，成功提交对象。读回时，Worker 将键、本卡地址和长度交给 `batch_get_into_multi_buffers`，客户端取得副本描述并发起 READ。不同的硬件和传输配置可能经中间缓冲区。D2rH、rH2D 描述的是起点和终点。[Store PUT / GET](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L715-L767) · [提交可读对象](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/client_service.cpp#L3418-L3426) · [Ascend transport 的传输模式](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/docs/source/design/transfer-engine/transport/ascend_direct_transport.md#L99-L109)

<!-- /DETAILS -->

## 逐层传输与 Decode 端暂存

前面的 64 KiB 按整页统计。模型有多层时，P1 还可以按层把 KV 交给 D1。假设 D1 已经准备好目标页。P1 写好第 1 层可发送的 KV 后就可以提交传输，继续算后面的层。这样有机会缩短最后一层算完后的交接等待。Ascend 主干已有实验性的 Mooncake V2 逐层推送，D 等本次交接所需的发送端完成后才报告就绪。若前缀副本在 A 段，P1 从 A 读前缀仍走 rH2D。[Ascend 已合入的逐层推送 PR](https://github.com/vllm-project/vllm-ascend/pull/20940) · [两端的完成条件](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L65-L126)

**池化本身也可以逐层。** 现在只看 P0 写入共享 DRAM、P1 读回前缀这一段。给 SQL 例子添上第二层普通 Attention。固定一个缓存组、一个流水线阶段、一个存储 rank，两层各有 32 KiB 的前缀 KV。逐层 Store 路径给这个完整块建一个对象，按各层自己的字节范围写入。P0 写完第 0 层的 32 KiB，另一层还没写，P1 此时查这个对象会怎样？只有等两层写入并成功提交，这个 64 KiB 的块才会作为可复用的命中返回。实际偏移来自各层缓存布局。[对象组织与完整提交](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md#L43-L84)

<!-- MOBILE_FIGURE: ![逐层写入与提交的先后关系，窄屏版](../dist/assets/pool-layer-commit-mobile.svg) -->
![同一前缀块的两层先后写入。左侧 P0 生产 KV，中间的 Store 在整个对象提交后才向查询方报告命中。右侧 P1 按层读回，每层 Attention 等待本层 KV 到卡。箭头表示依赖，行距不表示用时。](../dist/assets/pool-layer-commit.svg)

命中以后，P1 可以分两次把数据取进显存。第 0 层的 Attention 只需等第 0 层的 32 KiB 就绪。若预取深度允许提前提交下一层，第 0 层计算时，第 1 层的读回就有机会推进。到了第 1 层，既要有上一层产出的隐藏状态，也要有本层读回的 KV。两件事里较晚完成的那件决定何时能开算。把这一例子扩大到 3 个块、2 个存储 rank 和 2 层时，按块和 rank 建对象是 `3 × 2 = 6` 个对象；每层单独建对象则是 `3 × 2 × 2 = 12` 个。两种计数下要保存的 KV 内容一样多。[预取深度与本层等待](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md#L57-L84)

若要把数据直接写到 D 的目标页，上游 vLLM 的 `MooncakeConnector` 有独立的逐层路径。P 和 D 都选 `transfer_mode="layerwise"`，D 提供目标缓冲后，P 可以趁后面的层还在计算时发出已就绪的块。D 仍要等所需传输全部完成。这个实现于 2026 年 12 月合入，合入点要求直接使用该连接器。播放器里将池化与请求级拉取组合起来的 `MultiConnector` 配置不能直接套在这里。社区 RFC 讨论的消费确认与更细粒度回收仍需分别核对实现。[上游合入记录](https://github.com/vllm-project/vllm/pull/65613) · [配置、就绪与组合限制](https://github.com/vllm-project/vllm/blob/b54c779b/docs/features/mooncake_connector_usage.md#L43-L91) · [社区 RFC](https://github.com/vllm-project/vllm/issues/61787)

### 如果交接也经过共享池，D 还要取那个只有一个 token 的尾页吗？

Ascend 在 2026 年 12 月合入了实验性的 `LayerwisePoolConnector`。选用这条路径时，P 把完整块及交接所需的尾部数据发布到池中。Proxy 把请求的交接标识、协议与长度传给 D；D 按内容和布局找到自己需要的对象，从池中恢复。这个实现要显式启用，使用 MemCache 后端，两端需匹配缓存布局和 Store 分片配置。它让 P1 和 D1 可以复用池里的完整块，改变了播放器中“D1 从 P1 显存直接拉两页”的数据路径。[连接器的实现与条件](https://github.com/vllm-project/vllm-ascend/blob/6f33a7ea/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L143-L192) · [合入记录](https://github.com/vllm-project/vllm-ascend/pull/21000)

沿普通 Attention 块的接收代码复算一次。仍用 128 个位置一页、D 本地没有前缀的教学条件。R2 长 129，D 要留最后一个输入在本地重新计算，因此接收范围先到 `129 − 1 = 128` 个位置。位置 0～127 恰好填满一页。位置 128 的阈值单独开了下一页，D 这次可以跳过只含它的尾对象，恢复整页前缀后再为阈值分配本地页并计算。若输入长 130，接收范围变为 129，位置 128 的 KV 已落进第二页。D 这次就需要读尾对象，之后才有历史可用于重算位置 129。只差一个输入，所需对象就从「完整块」变成「完整块加尾块」。这段是按代码走读；这个快照中，用来保护交接对象的软固定接口还没有向底层发出实际请求。如果池空间紧张，对象可能在 D 取走前被淘汰，导致这次交接失败。[D 端接收范围与尾对象分支](https://github.com/vllm-project/vllm-ascend/blob/6f33a7ea/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L35-L118) · [对象发布和淘汰限制](https://github.com/vllm-project/vllm-ascend/blob/6f33a7ea/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L73-L99)

<!-- DETAILS: 经过 Decode 机主机内存的两跳交接 -->

选用 `MooncakeD2RHConnectorV1` 时，D 的 Worker 可以先把 P 的 KV 拉入 D 机器注册的 Host 暂存区，再从这台机器的 DRAM 载入本卡 HBM。对应到前面的部署，数据依次经过 **P 机 B 上的 P1 显存 → Decode 机的主机暂存区 → 同一台 Decode 机上的 D1 显存**。第一跳从 P1 看是 D2rH，第二跳从 D1 看是同机 H2D。暂存区由 D 的 Worker 注册，服务于本次交接。若 D 的主机内存中已有有效副本，对应块就可省去第一跳，已有本地 HBM 前缀也可减少第二跳。首跳完成后可通知 P 释放源页。所有依赖的 H2D 结束后，D 才解除 Host 页引用。[两跳与两级命中](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L161-L189) · [官方验证的硬件与模型](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#L969-L983)

![独立的 PD 两跳配置。图中的 P 机对应运行 P1 的机器 B。第一跳写入 Decode 机的主机暂存区，第二跳从暂存区读入 D1 的显存。](../dist/assets/kv-pool-d2rh-staging.svg)

回到单层的 129-token 请求。假设 D 的 DRAM 已留有第一块有效前缀，第二块缺失，D1 的 HBM 还是空的。在本例的整页传输条件下，第一跳从 P 只补第二块（32 KiB）。到了第二跳，D1 仍要把两块都搬进自己的 HBM（64 KiB）。两跳的完成信号各管一端，首跳读完允许 P 释放源页，D1 要到第二跳结束才有可供 Attention 使用的两页。若只看一次跨机 READ 的字节量，就会漏掉 D 本机的 64 KiB 与这段等待。[D2RH 两级命中与页保留条件](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L161-L189)

<!-- /DETAILS -->

相邻章节记录了多卡服务中实际观察到的传输与完成时序。本章两台 Prefill 机器共享 DRAM 的配置还没有做服务性能对照。[PD 分离系统与 KV 生命周期](PD分离系统与KV生命周期.md)

## 池化对首个输出、吞吐和内存占用的影响

回到两次 SQL 补全。先只关闭共享池，保留原来的 P→D 交接方式和请求路由，P0 和 P1 都没有命中本地缓存。两个 P 各为 129 个输入位置计算 KV，共 258 个。再打开共享池，让 R2 在 R1 的前缀块已写好、可读时到达。P0 仍计算 129 个位置，P1 只计算 1 个，合计 130 个。P1 处理最后一个位置时，Attention 仍要读取前 128 个位置的 KV。

两条请求中有一条从池里读到了前缀，按请求算是 1/2。若按两条请求提交的全部输入计算，复用的是 128/258，约 49.6%。这里数的是输入位置，没给每个位置假定相同的计算时间。vLLM 还可以按引擎记录 Prefill 实际新计算 KV 的 token 数，以及连接器查询和命中的 token 数。核对 258 和 130 时，只统计 P0、P1。D 端交接后的计算要单独看。[vLLM 服务指标与计数单位](https://docs.vllm.ai/en/latest/usage/metrics/)

**用户等第一个输出的时间（TTFT）。** P1 少算了 128 个位置，代价是先查共享池，再把 32 KiB 读进显存。只有省下的计算和排队时间超过首个输出之前新增的等待，用户才会更早看到补全。本例由 D1 返回输出，它仍要从 P1 接收两页，共 64 KiB。比较开关前后的 TTFT，要从客户端发出请求计到收到第一个非空输出，再对照 P 的排队、前缀读回、Prefill 和 P→D 交接的时间。可能并行的步骤应按实际先后分析。[前缀缓存的作用范围](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) · [客户端时延指标](https://docs.vllm.ai/en/latest/benchmarking/cli/#understanding-the-latency-metrics)

**首个输出之后的间隔。** 在这个 PD 配置下，D1 后续仍要逐步生成同样数量的输出 token，P 上省下的是输入计算。在单机混部中，如果先前的停顿来自较长的 Prefill 占用了同一张卡，减少重复 Prefill 有机会缩短同批其他请求的输出间隔。反过来，读回 KV 的拷贝如果需要与计算争用带宽，也可能拉长间隔。可以分别看客户端相邻输出事件的间隔（ITL），以及每条请求从首个到最后一个输出的时间除以后续输出 token 数（TPOT）。输出只有一个 token 时，后者没有定义。[混部时的输出间隔](LLM推理调度与执行.md) · [流式返回的计时口径](投机解码与流式指标.md)

**系统每秒能完成多少请求。** 如果请求原先主要排在 P 端，共享前缀又经常命中，P 少做重复计算，就可能更早处理下一条请求。如果瓶颈已经在 D 端或传输链路，P 更快完成也可能只是让请求更早进入下一处队列。固定到达率时，如果两组都能及时处理全部请求，每秒完成的请求数可能一样，差别体现在 TTFT。要比较服务容量，可以逐档提高到达率，观察在相同的成功率、TTFT 和 TPOT 要求下，各自能持续完成多少请求，同时记录每秒实际生成的输出 token 数。[服务压测的负载与指标](https://docs.vllm.ai/en/latest/benchmarking/cli/)

**主机内存和传输带宽。** 本例的单层前缀在池中占 32 KiB 的 KV 数据，A、B 为 Store 注册的 DRAM 容量还要单独计算。P1 仍需分配显存页供 Attention 读取。播放器里的一次 PUT 和一次 GET 各传 32 KiB，把副本放在 A 段时只有 GET 跨机，放在 B 段时只有 PUT 跨机。两种放置下，两个 D 各自的 64 KiB 交接都还在。这些是按 KV 内容计算的字节数，链路上的实际流量还包含传输协议开销。当前缀很少复用或副本在下次命中前已被淘汰，保存这些块仍会占用主机内存和写入带宽。[Store 的内存配置](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L145-L155) · [Store 的 PUT 和 GET](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L715-L767)

做服务对照时，两组使用同一模型、硬件、P/D 配比和路由，重放相同的输入、到达时刻和输出长度。模型预热后，让两组从相同的本地缓存状态开始。开启共享池的一组分别统计首次写入和随后命中的请求，以免一批很快的命中掩盖了未命中请求的等待。先关闭 profiler，重复测量客户端 TTFT 和从发出请求到收到最后一个输出的端到端时延，报告中位数和 P95、P99，同时统计吞吐。再按相同负载采集 Trace，核对查找、读回或交接是否让后续计算等待。这两条 SQL 请求能算出少算的位置和传输的字节数，实际时延和吞吐变化仍需上述对照测量。[实验对照流程](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/README.md#特性前后对照的固定流程)

### R2 同样命中 128 个位置，换副本位置后少等了哪一段？

再做一个两组都开共享池的对照。R2 固定到机器 B 的 P1，P1 显存都从该前缀未命中开始。负载开始前确认对象可读，且它在两组分别只由 A 或 B 的 Store 段提供。这样两组的 R2 都 GET 32 KiB、只新算 1 个输入位置，也都还有 P1→D1 的 64 KiB 交接。变量是 GET 来源：A 的 DRAM 要跨机到 B 的目标显存，B 的 DRAM 则在本机送入目标显存。若还要把 R1 的 PUT 算进整套流程，单独标出写入开始和对象变可读的时点。对象摆在 B 时，跨机工作可能从 R2 的 GET 换到了 R1 的 PUT。

以非逐层异步读为例，在 R2 的 P1 上用请求 ID、对象键与目标页配对 `batch_get_into_multi_buffers` 进入和返回、`get_finished()` 报回接收完成、请求继续调度以及第一个消费这些页的 Attention。GET 返回变早但 P1 准入没变，优先查队列和调度边界。P1 首次前向变早但客户端首输出没变，再量 D1 的交接就绪和可运行时点。客户端 TTFT 与 P1 各阶段间隔分别在各自时钟上算，跨机绝对时间比较需要校准。两组放置的字节账可按本例复算，哪段等待实际缩短仍需取同条件记录。[GET 与返回码](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L749-L778) · [异步非逐层的接收完成集合](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L917-L929)

### 本地已经命中，但要排队，R2 还值得等吗？

刚才固定 R2 去 P1，现在让同一条 SQL 补全有三种去向。仍用 129 个输入 Token、每页 128 个位置的普通 Attention。P0 显存有完整的前缀页，只用算末尾的阈值。P1 显存没命中，但在远端 Store 找到了同一块，需要取回 32 KiB，再算阈值。第三个实例 P2 作为冷算对照，显存没有这块，且本次关闭 Store 读取，因此会把 129 个位置全算一遍。三路使用相同模型，各自单独处理 R2，最后都把这次请求交给同一台 D1。[本地与额外外部命中长度](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L247-L325) · [把池中对象读进本地缓冲](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L748-L767)

假设对这一条请求，P 端排队、读回和前向依次进行。命中后消费前缀并计算末尾用 1 ms，P2 从头算用 16 ms。P1 排队固定 4 ms，P2 到达即开算。为比较 P 端选路，把每条路线的 P→D 交接、D 首轮计算采样和返回合在一起固定为 6 ms。下图从客户端发出 R2 算到首个输出，不另计相同的入口开销；所有毫秒数用于手算，尚未在该部署上测量。

<!-- POOL_ROUTING -->

先保持 P0 排队 18 ms。P0 共用 `18+1+6=25 ms`。P1 若用 8 ms 取回，合计 `4+8+1+6=19 ms`，比 P2 的 `16+6=22 ms` 早 3 ms。把 GET 增至 11 ms，P1 与 P2 同为 22 ms；增至 12 ms，两者的先后就调过来了。这三次 P1 都复用同样的 128 个位置，差别落在等这份 KV 可读的时间上。

再把 P0 排队改成 15 ms，P0 也是 22 ms，GET 恰为 11 ms 时三路同时到达。一般地，设本地排队为 `q`，远端 GET 为 `g`，三路总时间依次为 `q+7`、`g+11`、`22` ms。本地与远端打平的条件是 `q=g+4`，两者是否也快过 P2，还要和 22 比。真实路由需要知道 R2 在哪个实例能复用多长前缀、队列要排多久、读回何时结束；原来四个 DP rank 的内置评分只读取其中一部分信息。[负载均衡与专家并行](负载均衡与专家并行.md)

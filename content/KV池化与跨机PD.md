# KV 池化：单机混部与跨机 PD

你在编辑器里写 SQL，光标前的最后一行是 `WHERE latency_ms > 100`。编辑器发起一次代码补全。你把阈值改成 `500`，又触发一次补全。两次请求都发给同一个模型，第一次由机器 A 处理，第二次分到了机器 B。B 的显存里没有这段 SQL 的 KV，还得把整段输入再算一遍吗？

假设分词后，两次输入的前 128 个 token 完全相同，末尾的 `100` 和 `500` 各占一个 token。因果 Attention 在计算前 128 个位置时看不到后面的阈值。末尾的阈值改了，这段前缀的 KV 仍能复用。设每页正好放 128 个位置。如果 A 已经把这一页的 KV 存进共享池，B 就可以读回整页，只计算末尾的 `500`。

跟着第二次请求走一遍时，留意两个读 KV 的人。先是读入新请求的 P1 从池里找以前算过的前缀，再是负责生成的 D1 向 P1 取同一次请求的完整输入 KV。两次读取需要的数据范围不同。[在两次请求间切换，跟着 KV 找地址](#pool-walk) · [查到多少，何时能读](#pool-object-publication)

想看同一层的读写和计算怎样重叠，先试[四种池化时序播放器](#pool-timeline)，再对照[按层等待与源码](#pool-four-routes)。如果 D 也从池中读取 KV，切到[池内交接播放器](#pool-handoff-clock)看哪一片还没到。准备实际部署时，可以直接看[Mooncake 的 P、D 与代理](#pool-deployment)或[MemCache 的容量提供者](#pool-memcache)。想追一页 KV 的去向，可以从[三条传输路线](#pool-paths)、[逐跳播放器](#pool-transfer)、[从模型配置算字节](#pool-bytes)或[DualPath 的实现状态](#pool-dualpath)进入。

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

P0 刚给第二块申请了 DRAM 地址，P1 能把它计入命中吗？沿用 385 个输入、三个前缀键的例子，单独追 `h2` 的一个 32 KiB 普通 KV 对象。限定 Mooncake Store 的一个内存副本，P1 本地无命中。设 `h1` 已可读，`h3` 以前已发布且仍可读，本轮 P0 正补回曾被淘汰的 `h2`。这样只改变第二块的状态，就能看出连续查询何时延长。

| P1 发起存在性查询时 | Master 对 h2 能返回什么 | R2 的连续命中与剩余输入 |
| --- | --- | --- |
| P0 已获写入空间，副本还在 PROCESSING | 键可有元数据，但没有完成且可用的副本，存在性返回假 | 只命中 h1，共 128；还要算 257 |
| P0 的写入收尾，成功调用 PutEnd，内存副本可用 | Master 把目标副本标记完成，查询 h2 返回真；h3 也可继续计入 | 这次查询命中 384；取回三块后只算最后 1 个输入 |
| 写入没有完成，写方对这唯一的在写副本成功执行 PutRevoke | 这个副本被移除，h2 无可读来源 | 仍只命中 128；不能直接跳去取 h3 |

![单内存副本场景。h2 写入完成或撤销后分别重新查询，得到的连续前缀可能是三块或一块。](../dist/assets/pool-object-publication.svg)

这里的两个命中数来自**两次查询时刻**。早先查到 128 的那次调度不会因为 P0 随后提交，就自动变成命中 384。查到 384 也只是取得可复用的前缀长度；按本例对象大小，P1 随后还要把 `3×32 KiB=96 KiB` 读进本地页，Worker 才有这三块数据可供前向使用。教材里的提交和撤销分别指 Store 的写操作，单次 HTTP 请求取消会怎样传递到 Store，要另查调用它的连接器。[创建写入中的内存副本](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/include/allocation_strategy.h#L377-L406) · [成功完成](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L5465-L5483) · [撤销在写副本](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L5728-L5798) · [存在性检查](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L2900-L2926) · [可读所需条件](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/master_service.cpp#L4560-L4567)

回到 129 个输入的 R2，第一块存在池里，P1 本地一块也没有。在本例的普通缓存组中，P1 的 `get_num_new_matched_tokens()` 先记下 `LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=128, can_load=False)`。前两项给 Scheduler 算出还需从池里补的 128，第三项提醒 Worker 这次读取还没有获准发起。P1 为请求分到目标页后，`update_state_after_alloc()` 确认还要从池里取回的位置数正好是 `128−0`，才将 `can_load` 设为 `True`。Worker 的 `start_load_kv()` 检查这个开关：走异步配置时把请求送进接收队列，完成读回才可用这些数据计算末尾的 `500`。如果 R2 迟迟没有获准调度、下一次查询时对象又消失，连接器在重查前先删掉这条请求的旧 LoadSpec；本次未命中会返回零，不会把上一次的 128 当成可读数据。[创建及重查读取计划](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L263-L273) · [记录命中与准入初值](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L308-L341) · [分配后才放行](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L390-L405) · [Worker 检查开关并入队](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1384-L1426)


## 复用上一次请求的 KV，传递本次请求的 KV

R2 一共读了两次 KV，读取的范围不同。P1 从共享池取回 P0 为 R1 算过的公共前缀，省去重复的 Prefill。接下来 D1 要处理的是 R2，除了公共前缀，还需要 P1 刚为 `500` 算出的 KV。即使池中没有命中任何前缀，P 算完后仍要和 D 交接。本例的 AscendStoreConnector 在 D0、D1 上采用消费者默认配置，关闭查询和 Decode 保存，两个 D 各自从对应的 P 拉取数据。 [连接器组合](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L245-L251) · [D 端独立开关](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1603-L1616)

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

<a id="pool-four-routes" data-section></a>
## 同一份前缀，换后端或改成逐层读写，谁还在等？

假设我们有两层普通 Attention，编号为 0、1。把两次 SQL 补全各暂停一次。第一次暂停在 **P0 已算完第 0 层**。它能否一边算第 1 层，一边把第 0 层的公共前缀写进池？第二次暂停在 **P1 只取回第 0 层**。它能否马上拿这层的历史来算新阈值 `500`？前一个问题要看 P0 如何向池中写入 KV，后一个要看 P1 如何从池中读取 KV。

先把本章单层的 32 KiB 乘以两层。P0 从头计算 R1 的 129 个输入位置，只有前 128 个位置组成可复用的完整块，所以 P0 **向池中写入 64 KiB**。等这个对象可读，P1 收到 R2。它的显存里没有这段前缀，于是**从池中读回 64 KiB**，再算一个新位置。D0、D1 也都没在本地命中前缀，按本章整页交接约定，每次都要拿到 2 层 × 2 页 × 32 KiB＝**128 KiB**。这就是图上池子只传一块、D 却要接两页的原因。只算 R2 的前缀读取和交接，共搬 192 KiB，具体有多少跨机还取决于副本位置。

这里同时接了两个子连接器。P 端的 `AscendStoreConnector` 管前缀存取。两端的 Ascend `MooncakeConnectorV1` 管本次请求的直接交接，D 发起 READ。D 既不查询 Store，也不把生成阶段的完整块写回 Store。因此，**换前缀后端时，先看 P 与池之间变了什么**。若让本次请求也经池交接，后面还有一条有不同等待条件的路线。[双连接器与角色](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L275-L314) · [D 也经池接收时的时序](#pool-pd-critical)

### 怎么在播放器里复现一次等待？

先选 R2、逐层和每次 32 KiB 用 1 格。时间轴上的数字标出各步开始和结束的时刻。时刻 0～1 查前缀，1～2 准备目标页和本次读取所需的信息。2～3 读第 0 层。接着第 0 层计算用 2 格，下一层读取只用 1 格。把时间拉到 4，第 1 层的旧 KV 已到，P1 还要等第 0 层交出计算结果。把传输改成每次 3 格再走一遍，这次先到的是计算结果。看橙色的「等 1」出现在哪里。

<!-- POOL_TIMELINE -->

每格只用来演算先后。查找、准备和交接控制各取 1 格，每层计算 2 格，PD 直连固定 2 格，D 只画第一段计算。每 32 KiB 池传输用 1 格或 3 格，两层整块用时取两份之和。逐层写完另画一格发布，整块写把发布计入调用。图中「已写入」只累计已完成的片段，整块调用在返回前不会先加半块。后台线程能否及时运行、传输是否争用同一链路，都要在设备上测量。

![在相同的两层计算与传输假设下，整块 GET 把六格读取放在第一层之前。逐层 GET 让第 1 层读取与第 0 层计算交叠两格，仍有一格需要等。D 的直接交接在 P 的前向及交接信息就绪后开始。](../dist/assets/pool-get-timeline.svg)

把读取时长调到 3 格后，可以沿着刻度复算。整块读取从时刻 2 持续到 8，两层分别在时刻 10、12 算完。逐层读取时，第 0 层的 KV 在时刻 5 到齐，第 0 层计算到 7，第 1 层旧 KV 要到 8 才到齐，所以后者从 8 算到 10。两条路都读了 64 KiB。**第 1 层开算时刻＝第 0 层计算结束和第 1 层读完两者中较晚的那个。** 逐层这条路的等待为 `max(0, 8−7)＝1` 格。这里把预取开始放在本层计算窗口的起点。若它更晚才获得资源，能和计算重叠的传输时间就更短。

**任务排进队列时，传输已经开始了吗？** 保持 R2、逐层、每 32 KiB 用 3 格，把「何时开始预取第 1 层」改为「还要排队 1 格」。第 0 层依然在 5～7 计算。第 1 层的读取任务虽然已经入队，假设通过计算流事件后还要等到 6 才有传输资源，就要到 9 才能交付。真正同时做的工作只有 6～7 这一格，计算流从 7 等到 9。把进度条拖回时刻 5，能看到「排」和「算 0」同时出现，已读回的容量仍是 32 KiB。若每次读取只需 1 格，延后到 4 开始也能在 5 赶上第 0 层算完。这是为了模拟资源争用加的一格，不对应任何配置开关。[预取任务入队和事件](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1695-L1749)

换到 R1，选逐层写入，每次传输用 3 格。第 0 层的 KV 在时刻 4 就绪。逐层发送线程从 4 写到 7，P0 在 4～6 算第 1 层。第 1 层虽在 6 算完，同一发送线程还在忙，第二次写从 7 开始，到 10 结束，11 才发布。与此同时，P0 已经能交出本次直连需要的源页，D0 在本例的时刻 9 就收齐了。此时另一个 P 若抢先查池，还不能把在写的块算作命中。**D 已收齐、前缀可复用、P 源页可再次分配，分别看各自的完成条件。**

### 四种配置究竟改了哪条调用？

下面使用同一份 vLLM-Ascend 开发提交 `c8c0106b` 的普通前缀路径，配合上游 vLLM `459c48f0` 的 V2 接口读代码。固定单个缓存组、单 rank、独立的各层 KV 页、纯 DRAM、完整块、eager 前向，关闭草稿模型和跨层复用。R1、R2 在每种配置下分别从头执行。不要把一个后端写出的地址交给另一个后端。表中只列 P 端 `AscendStoreConnector.kv_connector_extra_config` 的差异，保留部署小节的连接器角色、`lookup_rpc_port` 和对应服务配置。

| P 端设置 | R1 怎样写入，何时可复用 | R2 怎样读回，P1 的第一次等待在哪里 |
| --- | --- | --- |
| `backend="mooncake"`，`use_layerwise=false` | 前向后发送线程用 `batch_put_from_multi_buffers` 交付两层。按整对象成功结果确认写入。 | 通过 rank 0 的查询服务查键，按目标地址调用 `batch_get_into_multi_buffers`。本例等 64 KiB 整体成功。 |
| `backend="memcache"`，`use_layerwise=false` | 同样先产出两层，用 `batch_put_from_layers` 从本地写向全局池。 | 用 `batch_get_into_layers` 把各层地址一次交给 SDK。名字里有 layers，本例仍等整次调用。 |
| `backend="mooncake"`，`use_layerwise=true` | 为这个块创建写入会话，每层只写自己对应的区间。最后一层成功后提交这个键。 | 创建读取会话。第 0 层的数据读完即可使用，在允许预取时发起下一层的读取。 |
| `backend="memcache"`，`use_layerwise=true` | 先分配池里的地址，每层按地址复制。收齐计划中的写入后报告写成功。 | 先取得读租约和地址，再分层 `batch_copy`。第 0 层等待自己的加载事件，收尾还要释放读保护。 |

非逐层的两组都显式取 `load_async=false`。逐层的两组让 `layerwise_prefetch_layers=1`，普通 MemCache 例子保持 `use_scheduler_lookup=false`。P 端换成逐层时，将下面的字段放入原来的 Store 子项。若后端选 MemCache，换掉其中的 `backend`，并按 [MemCache 部署](#pool-memcache)启动相应服务。这里沿用普通池化分支，省略 `store_tp_size`。源码看到该字段会选择另一套共享布局与传输实现。D 的 Store 子项继续使用 `use_layerwise=false`。[调度器与 Worker 的选择分支](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L77-L105) · [预取层数与布局](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L336-L376) · [两端配置约束](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L21-L49)

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "backend": "mooncake",
    "lookup_rpc_port": "0",
    "enable_lookup": true,
    "use_layerwise": true,
    "layerwise_prefetch_layers": 1
  }
}
```

### 非逐层读写，函数叫 wait_for_save，谁真的在等？

R2 到达时，调度器先求出本地已算长度，再问池子能接上多少。非逐层的查询经本机 IPC 到 rank 0 的查询服务。它把命中长度交回调度器。等 P1 为 R2 分配好显存页，执行侧才有接收地址。下面的箭头按调用和数据交接的方向读，跨进程、跨线程处分别换行。[查询客户端与服务线程](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L113-L147) · [服务端处理查询](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L203-L258) · [分配后设置 can_load](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L442-L479)

```text
P1 Scheduler    get_num_new_matched_tokens → _lookup_external_hit_tokens → client.lookup
查询服务         process_request → pool_worker.lookup_scheduler → 返回连续命中长度
P1 Worker       ActiveKVConnector.pre_forward → bind_connector_metadata
                → _start_load_kv → AscendStoreConnector.start_load_kv
                → KVPoolWorker.start_load_kv → prepare_value → m_store.get
Mooncake        MooncakeBackend.get → batch_get_into_multi_buffers
MemCache        MemcacheBackend.get → batch_get_into_layers(COPY_G2L)
```

最后两行按所选后端走其一。把 P1 的第 9 页摊开，假设每层 K、V 各占 16 KiB。一次 GET 的目标列表可以含第 0 层 K9、V9 和第 1 层 K9、V9 四个片段。P1 先调用 `torch.npu.current_stream().synchronize()`，等当前计算流此前的工作完成。这样，若前面还排着目标页清零，清零就不会覆盖刚读回的 KV。后端成功返回且状态检查通过，才沿这条正常路径继续前向。任何一片还在路上，都不能以“第 0 层好像已经传完”为由提前读它。[同步 GET 的片段组织和返回检查](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1722-L1816) · [清零与读取的屏障](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1960-L1965) · [Mooncake GET](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L857-L901) · [MemCache GET](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L694-L737)

再回到 R1 的写入。如果给 `finish_forward()` 打了断点，刚在模型出口停住时，为什么可能还没有那次整块 PUT？本例单 rank，关闭草稿模型。Ascend V2 在 `execute_model` 中调用父类，前向结束时执行 `finish_forward()`。随后在 `sample_tokens` 中调用父类，走到 `post_forward()` 才触发这次 `wait_for_save()`。播放器把最后一层结束到保存提交之间的细节压到同一条边界上。打开草稿模型时还要看是否推迟到 `finalize_step`。[Ascend 执行入口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/worker/v2/model_runner.py#L979-L985) · [模型出口](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/v1/worker/gpu/model_runner.py#L2241-L2261) · [采样入口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/worker/v2/model_runner.py#L480-L485) · [采样与收尾条件](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/v1/worker/gpu/model_runner.py#L2419-L2437)

配置里写的是 `MultiConnector`，Ascend 在注册时把它指向 `AscendMultiConnector`。本轮结束时的保存操作由父类分发，逐层的等待与保存则由 Ascend 分别转发给子连接器。[注册](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/__init__.py#L74-L88) · [本轮结束时的保存操作](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L247-L250) · [逐层等待](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L329-L339) · [逐层保存](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/ascend_multi_connector.py#L365-L377)

保存钩子记录设备事件并把任务排给发送线程。**负责等这次设备事件的是发送线程。** 它等完才能读取 P0 的源页。普通设备 KV 路径里，这个函数返回时后台写入可能还没结束。启用传输组时，下一次 `execute_model` 会先调用 `handle_preemptions`，即使这一轮没有发生抢占也会经过这个入口。若 `wait_for_previous_save` 还在等上一批写完，下一轮就可能被拖住。[复用缓冲前的入口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/worker/v2/model_runner.py#L940-L945)

```text
P0 Worker   execute_model → pre_forward → 模型前向 → finish_forward
            sample_tokens → post_forward → AscendMultiConnector.wait_for_save
            → MultiConnector.wait_for_save → AscendStoreConnector.wait_for_save
            → KVPoolWorker.wait_for_save → current_event.record → add_save_batch
发送线程     _handle_request → _handle_stored_request → current_event.synchronize
            → m_store.put → Mooncake 的 batch_put_from_multi_buffers
                         或 MemCache 的 batch_put_from_layers(COPY_L2G)
下一步入口   handle_preemptions → wait_for_previous_save → 等上一批保存完成
```

这也解释了两种看似矛盾的现象。保存的后台阶段有机会与另一路 PD 读取并行，但要等这一份新前缀的读者，必须等可读的发布结果。模型进程若使用了额外的 Host 镜像，保存代码还有直接等待发送队列清空的分支，不能把图里的并行机会照搬过去。[V2 前向前后钩子](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/v1/worker/gpu/kv_connector.py#L206-L235) · [普通和延迟收尾](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/v1/worker/gpu/kv_connector.py#L276-L321) · [记录和入队](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1828-L1848) · [发送线程等事件后写池](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py#L1142-L1168) · [再次使用缓冲前的等待](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L466-L474)

<!-- DETAILS: 把 load_async 改为 true，R2 能不能先算第 0 层？ -->

在非逐层分支，调度器把需外部加载的位置数和异步标志一起交出。Worker 把整块请求交给接收线程。V2 在这步没有同步加载需求时，可把启动加载推到前向后的钩子。R2 在等自己的外部 KV 时，调度器有机会安排**其他已就绪请求**。等完成信息回到调度器，R2 才能继续使用这些块。若没有别的工作，异步提交本身填不住这段空白。逐层调度器另把 `load_async` 设为 false，逐层预取靠下面的接收线程和每层事件推进。[异步标志的返回](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L373-L396) · [异步接收任务入队](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1689-L1703) · [逐层设置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_scheduler.py#L53-L74) · [异步接收后的请求恢复](PD分离系统与KV生命周期.md)

<!-- /DETAILS -->

### 逐层预取时，第 1 层已经排队，何时才能开始传输？

先看一个容易追错的入口。普通逐层 Worker 的 `start_load_kv()` 直接返回。任务准备提前到了 `bind_connector_metadata`，真正的发起和等待则在每层 Attention 附近。若只记录 `start_load_kv()` 的调用时间，可能完全看不到那两次 32 KiB 的读回。[绑定时准备层任务](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L481-L514) · [空入口及每步初始化](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L621-L707)

```text
P 的执行线程   bind_connector_metadata → prepare_layerwise_step
               → process_layer_data → prepare_sessions → 构造各层读写任务
第 0 层入口    wait_for_layer_load → _submit_ready_layer_loads
               → 第 0 层读任务入队，第 1 层读任务带着 load_gate 入队
接收线程       读第 0 层 → 检查结果 → 唤醒等第 0 层的线程
计算流         第 0 层进入允许预取的窗口 → 记录设备事件 → 执行计算
接收线程       等 load_gate 对应的设备事件 → 读第 1 层 → 通知完成
第 1 层入口    wait_for_layer_load → 等本层完成信号并检查线程异常 → 成功后读取历史 KV
```

什么时候能传输第 1 层的 KV？什么时候才能计算第 1 层？第 0 层只需要自己的旧 K、V。等这些字节到位，计算流进入允许预取的窗口，接收线程便可以搬第 1 层的历史。第 1 层计算还要用第 0 层产出的隐藏状态，所以它得等两件事。预取深度为 1，表示最多提前读取下一层的数据。第 1 层的计算仍要等第 0 层算完。[窗口起止与下一项游标](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1695-L1748) · [每层的实际等待与异常处理](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1806-L1855)

可以在源码里找到三种不同的信号。

| 信号 | 谁发给谁 | 这一步能证明什么 |
| --- | --- | --- |
| `layer_load_finished_events[i]` | 接收线程唤醒等第 i 层的执行线程 | 等待可以结束。部分错误分支也会唤醒，收到通知不能证明每个块都有效。 |
| `AttentionLoadGate` | 当前层的计算流记录事件，负责后续层的接收线程等待它 | 设备执行到这个事件时，才能开始复制后续层的 KV。CPU 提交任务时，设备可能还没执行到这一步。 |
| `sync_save_events[i]` | 计算侧为第 i 层记录设备事件，发送线程在读取源页前等待 | 发送线程可以安全读取当前层的 KV。接下来还要将其写入池中，最后提交对象。 |

播放器只走成功分支。若接收线程本身发生致命异常，本层等待处的 `raise_if_failed()` 可以抛错。某个 Mooncake 范围读取返回失败码、某次 MemCache 复制失败，还可能只标记受影响的本地块。上游 V2 汇总传输结果时用 `get_block_ids_with_load_errors()` 取出这些块，交给调度侧处理。排障要同时查完成事件、异常和 `invalid_block_ids`。[等待处的异常](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1836-L1845) · [Mooncake 读取失败](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L932-L950) · [MemCache 复制失败](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L1025-L1041) · [V2 汇总结果](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/v1/worker/gpu/kv_connector.py#L396-L404)

在普通 Attention 的上游包装器里，`maybe_transfer_kv_layer` 把等待放在被包装的注意力调用前，把保存放在调用后。Ascend 的 `forward_impl` 进入 `attention_transfer_window()` 时，会记录 `AttentionLoadGate` 要等待的设备事件。另一些后端通过 `wait_for_kv_layer_from_connector` 在当前层加载返回后记录。查找事件的记录位置时，要先确认实际使用的 Attention 后端。上面的时序以普通双层例子解释依赖，后端若还要复用同一片 HBM，接收线程还可能等前一层保存完成或缓冲区空出来。[上游 Attention 包装器](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/model_executor/layers/attention/kv_transfer_utils.py#L38-L58) · [Ascend 普通 Attention 窗口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/attention/attention_v1.py#L1394-L1410) · [另一种记录位置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/attention/utils.py#L671-L707) · [预取任务等待的设备事件](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/attention_fence.py#L29-L103)

### Mooncake 逐层，块键相同，怎么只读其中一层？

假设这个教学对象把两层紧密排列，每层先 K 后 V。第 0 层占字节区间 `[0, 32768)`，第 1 层占 `[32768, 65536)`。要把第 1 层装回 P1，同一个键就能定位对象，再给出层内两段偏移和本卡 K9、V9 的目标地址。实际代码根据布局构造偏移数组，遇到间隙会拆段。这里的 `session` 指一次围绕对象的读写会话。

| 时点 | Mooncake 的代码做了什么 | 此时能继续做什么 |
| --- | --- | --- |
| R1 准备 | `BlockKeyDataPlane` 为尚缺的块调用 `batch_put_start`，后端打开 `batch_put_session_start` | 分到本次写入的空间，其他请求仍不能把半成品当完整前缀。 |
| R1 写层 | `_submit_layer_save` 记录事件，发送线程在 `_handle_range_request` 等事件，再调 `batch_copy_put` 写本层范围 | 第 0 层发送可与第 1 层计算重叠。某键的范围写失败时，发送线程会尝试撤销该键。 |
| R1 发布 | 到达最后一个所需层，仍成功的键进入 `batch_commit → batch_put_session_end` | 成功提交后才可供后续 R2 查到。同一块跨两层只需这一次完整发布。 |
| R2 取层 | `batch_get_start` 开读会话，接收线程逐层调用 `batch_copy_get → batch_get_into_multi_buffer_ranges` | 第 0 层按自己的完成信号开算。最后一层所需读取结束，`finish_sessions` 关闭 GET 会话。 |

底层调用中，PUT 传的是对象内的目的偏移，GET 传的是对象内的源偏移。看到它们传入的本卡指针不同，只要键、布局和范围匹配，两个 P 就能在各自的本地页里得到同样的 KV。[单组会话的创建与清理](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/block_key.py#L78-L194) · [范围写与提交](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L619-L668) · [按范围读取、等待预取事件与异常唤醒](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L917-L1007) · [两组 session 和 range 接口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L752-L809)

### MemCache 逐层，既然有了地址，为何还要拿读租约？

假设 P1 先查到一个副本的地址。它准备先读第 0 层，隔一段时间才读第 1 层。如果池子在此期间把原来的位置分配给别的对象，P1 拿着旧地址就无法保证读到原来的内容。租约是后端在约定期限内提供的读保护。GVA 是全局虚拟地址，指向池内数据。K9、V9 仍是 P1 的本地目标。要让当前层真正可用，还需完成从全局到本地的复制。

```text
R1 写    GvaDataPlane.prepare_sessions → _alloc_gvas_for_save → batch_alloc
         普通层 save_kv_layer → _submit_layer_save → 发送线程等本层设备事件
         → _copy_gva_layers → batch_copy(GVA, 本卡地址, 长度, 0)
         → 该键所需写入齐备 → batch_write_finish
R2 读    _prepare_load_gvas → _lease_step_load_gvas → _lease_load_gvas
         → batch_add_lease → batch_get_key_info → 构造各层的地址向量
         接收线程 → _copy_gva_layers → batch_copy(GVA, 本卡地址, 长度, 1)
         → 本层完成信号 → 对应 Attention 消费
收尾      get_finished → 排空依赖读保护的传输 → batch_remove_lease
```

这里选 Worker 持有读租约的成功分支。方向 0 是本地写向全局（L2G），方向 1 是全局读到本地（G2L）。同一个 `_copy_gva_layers` 名字同时出现在发送类和接收类里，跟栈时要看线程和方向。第 0 层写完后，其他请求还不能把这段数据当作完整块。代码将需报告写完成的键放到最后一个相关任务上，并在报告前检查各次复制结果。若一次发布调用没收到成功响应，调用方还要考虑远端可能已经发布，不能直接删键。[分配、租约与地址取得](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py#L458-L626) · [发送与发布](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L762-L817) · [接收与方向参数](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L1040-L1119) · [收尾处的读保护](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L626-L645)

**最后一层的写入能和计算重叠多久？** 切到播放器的 R1、MemCache、逐层，把每次传输设成 1 格。第 1 层从 4 算到 6。普通 Attention 先执行 `reshape_and_cache` 把这一层的新 KV 写到显存，再进入 `attention_transfer_window`。本例假设在时刻 5 进入这个窗口。此时末层计算还没结束，但发送线程只要等写 KV 的设备事件满足，就能读取这些字节。第 0 层刚好在 5 写完，末层的 32 KiB 就能从 5 写到 6，和剩下的计算重叠 1 格。再用 1 格报告写成功，到 7 才可读。换成 Mooncake 逐层，这个提前提交的分支关闭，图里末层从 6 写到 7，到 8 才提交完。

为什么写入变慢后，两种后端的时序又一样了？把 1 格改成 3 格。MemCache 依然在 5 提交，但第 0 层要写到 7。末层开始传输的时刻取决于源数据就绪与发送线程空闲两者中更晚的一个，所以仍从 7 开始，10 结束，11 发布。**提前提交任务，实际传输仍可能要等。**

沿代码看，`_enable_early_tail_save` 要求 MemCache 逐层、强制 eager、各层 KV 来源独立。最后一个本地层还需有实际写任务、允许写入且不属于递归层。`wait_for_layer_load` 安装 `on_attention_enter` 回调，窗口触发 `_submit_tail_save_at_attention → _submit_layer_save`。普通 `save_kv_layer` 随后再来，会通过 `_attention_saved_layers` 去重。切换注意力后端时还要确认它确实进入这个窗口。[启用条件](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L122-L128) · [注册回调](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1856-L1864) · [先写缓存](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/attention/attention_v1.py#L1492-L1508) · [进入计算窗口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/attention/attention_v1.py#L1394-L1410) · [调用回调](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/attention_fence.py#L92-L103) · [提交与去重](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1619-L1643)

还有一次等待发生得更早。该版本的 MemCache 逐层调度器会把有块哈希的查找交给线程池。查询还没返回时，`get_num_new_matched_tokens` 可以交回 `(None, False)`，请调度器稍后再问。若本地已算长度没变，才可沿用这次结果。这里还没有 GET 进本卡的字节。即使查找可以和其他调度工作同时进行，当前层加载事件仍然要等。[异步查找及本地长度复核](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py#L98-L146)

<a id="pool-pd-critical"></a>
### 如果 D 也从池里拿这次请求，等待会移到哪里？

先沿播放器里的直连走。P1 完成后，`request_finished` 提供源块和端点，代理把交接信息发给 D1。D1 的接收端调用 `batch_transfer_sync_read`，把 P1 的 KV 直接拉入目标页，完成后通过控制消息通知 P。Store 的前缀发布和这条 READ 的完成有各自的条件。此时即便 P 逐层把 KV 写进池中，D1 也没有因此提前拿到本次请求的第 0 层。[P 的交接参数和块保留](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2062-L2145) · [D 组织整页读取](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1025-L1095) · [完成信号](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1537-L1569)

D1 收到两页，能直接从位置 129 生成吗？这里代理仍把原来的 129 个输入交给 D1。KV 页保存各层访问历史用的 K、V，要计算下一个 Token 的概率，还需要最后一个输入位置前向计算得到的 logits。按本例的普通 Attention、异步全命中、无额外窗口重放条件，调度器在接收完成后将已算进度从 129 退回 128。D1 以位置 0～127 为历史，重新计算位置 128 的 `500`，D0 对 R1 则重算 `100`。第二页确实参与过传输，最后一个位置仍要重算。图中 D 的一格专指这段计算，忽略调度排队。[全部命中时的进度修正](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/v1/core/sched/scheduler.py#L4131-L4145) · [同一请求在调度器里的恢复过程](PD分离系统与KV生命周期.md)

再换成实验性的 MemCache `LayerwisePoolConnector`。现在 D 的数据源变成了池，P 的发布就进入交接的必经路径。P 若用逐层模式，每层的写入任务可以提前交给发送线程。P 若用非逐层模式，完整对象的复制集中在收尾阶段。**两种配置都要等交接所需对象发布完成。** 对这次 PD 接收，D 按请求恢复所需对象。即使有后台线程，能与此时读取重叠的是 D 正在服务的其他请求，当前新请求要等各 rank 都恢复好。

```text
P   PoolPDWorker.prepare → 为完整块和尾部做计划
    逐层时 save_layer → SharedPoolTransfer.save_layer → 发送线程
    wait_for_save → PoolPDWorker.finish → finish_step → 完成整块和尾部发布
代理 转交 pool_pd_handoff_id、协议和长度
D   start_load → 交给接收线程或在本线程调用 _restore
    → _plans → backend.get → 核验每个返回值 → take_results
    → 必需 rank 全部完成 → 重算最后一个输入位置 → 继续生成
```

P 会把末尾不足一整块的 KV 单独存成一个对象，下文称为尾块。以 129 个输入、D 本地没有命中为例，D 先恢复前 128 个位置，两层合计 64 KiB。最后一个块只含位置 128，D 会直接跳过它。若改成 130 个输入，先恢复的范围变为 129 个位置，此时必须读取最后一个块。P 将最后两个位置存进同一个对象，D 会把整个对象取回。**要先覆盖多少个位置、实际读了多少个对象、最后重算哪个位置**，这三件事需要分开看。更复杂的模型还要检查有状态组件和草稿缓存。[两种写入方式的收尾](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py#L795-L858) · [尾块的选择](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L35-L121) · [接收、整对象检查和发布](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L134-L223) · [两端配置](#pool-handoff)

### 只增加一个输入位置，D 多读多少？

把刚才的交接暂停在 D 已分配接收页的时刻。假设两边各用两个张量并行分片，记为 A、B。它们分别保存不同的 KV 头。这里的 A、B 只标分片，不指开头的两台主机。为方便计算，每个分片仍取两层、每层每个位置 256 B，普通稠密 KV，无压缩、无复制，完整块长 128。P 从头计算，D 默认没有本地缓存，稍后再给 D 留一页本地前缀。这次 `store_tp_size=2`，两端 TP 都是 2，P 使用 eager。池内交接有自己的共享布局，前一个播放器的预取深度与末层提前提交都不带入。[共享布局校验](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py#L122-L154) · [逐层入口和交接分工](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/connector.py#L145-L184)

<!-- POOL_HANDOFF_CLOCK -->

先保持「两片显存都没有命中」。按一个分片算，完整块是 `128 × 2 × 256 = 65,536 B`。最后一个不满整页的块只保存有效部分。P 和 D 要做的决定不同。P 按算出的长度写，D 则先算出重算最后一个输入位置之前还缺哪些对象。[按每个头的有效位置截取尾部](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_layout.py#L501-L534)

| 输入长度 | P 每个分片写入 | D 需要的历史 | D 每个分片实际读取 | D 两片合计 |
| --- | --- | --- | --- | --- |
| 129 | 完整块加 1 个位置，65,536＋512＝66,048 B | 0～127 | 只取完整块，65,536 B | 131,072 B |
| 130 | 完整块加 2 个位置，65,536＋1,024＝66,560 B | 0～128 | 取完整块和尾块，66,560 B | 133,120 B |

为什么一个分片多读了 1,024 B，明明只多需要位置 128 的 512 B？`_plans` 先判断 `receive_end > complete × chunk_size`。输入长 130 时，左边是 129，右边是 128，必须取尾块。对象键记录的有效长度是 2，这个对象含位置 128、129。随后 `_restore` 检查各段从偏移 0 开始连续覆盖整个对象，才把地址与长度交给 `backend.get`。所以最后一个位置的 512 B 也读到了，D 仍要重新算它。按两个分片汇总多读 `2 × 1,024 = 2,048 B`，这里只加数据载荷。[选择尾块](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L99-L119) · [读完整对象与日志字节数](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L172-L201)

再按刻度走一遍。固定每层计算 2 格、逐层写每层 2 格。P 在 2～4 算第 1 层时，后台传第 0 层。4～6 写第 1 层，收尾要等发送队列排空。再用一格表示完整块和尾块的发布，到 7 才能交接。非逐层模式下，等两层在时刻 4 全部算完才开始保存，这里给完整块复制及发布 3 格、尾块复制及发布 2 格，到 9 才能交接。两种演算的复制与收尾合计都按 5 格，差别来自哪一段能和计算同时做。为了单看依赖，两个输入长度沿用相同的假设时长。这里重新从 P 开算计时，刻度与前一播放器分别起算。[逐层提交与等待发送队列清空](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py#L795-L859) · [完整块之后的尾块](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L208-L224) · [发布后产生交接信息](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/scheduler.py#L197-L224)

选逐层，代理从 7 到 8 转交信息。D 的 A 分片在 10 完成，B 在 12 才完成。在 10 暂停，状态栏显示「D 就绪 1 / 2」。A 手里已经有两层数据，但这条请求还缺 B 的那部分头，必须等到 12。图中 8～10 的「D 其他」假设已经有一批就绪请求，执行线程可以在后台接收期间给它们提交两格计算。切到「当前执行线程」，即 `background_pd_receive=false`，`start_load` 会在调用它的线程上直接执行 `_restore`。假设这批新工作也需要 A、B 两片一起提交，B 忙到 12 才返回，便没有刚才那两格机会。已经提交给设备的工作仍可能继续执行。这里固定了两次读取各自的时长，所以切换线程不会改变本请求收齐数据的时刻。`load_async=false` 是共享池普通读取的配置要求，D 的 PD 接收线程另由 `background_pd_receive` 控制。[选择接收线程](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/connector.py#L66-L73) · [同步与后台两条入口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L155-L170) · [回收接收结果及取消](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L242-L262) · [所有分片完成后准入](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L179-L189)

### D 已有完整第一页，P 还要写尾块吗？

把播放器里的「D 本地前缀」改成「两片都已命中前 128 个位置」。两端仍按两片均分，缓存组、头归属、哈希粒度不变，P 的池中仍无旧对象。**只改变 D 显存里的内容**。P 没有拿到 D 的本地页表，仍按本次输入发布完整块和尾块。

在 D 的 `PoolPDScheduler.get_num_new_matched_tokens()` 中，`length` 是输入长度，`num_computed_tokens` 是本地已能接上的长度。实际要补的位置数是 `count=max(0, length−1−num_computed_tokens)`。这个减一发生在 D 制订接收计划时。对照直连拉取，那里按 129 个位置收齐后才回退到 128。两条路最终都重算位置 128，中间实际读的范围不同。[核对协议与长度、计算还缺多少个位置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/scheduler.py#L68-L118)

| 改变输入长度 | D 的调度器怎样算 | D 的 Worker 收到什么任务 | 两个分片共从池读取 |
| --- | --- | --- | --- |
| 129 | `129−1−128=0` | 只处理交接引用，跳过 GET，然后在本地算位置 128 | 0 B |
| 130 | `130−1−128=1` | 完整页已命中，取回含 128、129 两个位置的尾块，重算 129 | `2×2×512=2048 B` |

为什么输入长度为 129 时，D 连等待接收这一步都省了？`count=0` 时不要求异步接收，`update_state_after_alloc()` 把请求放进 `releases`。Worker 在 `start_load()` 里调用 `_release_handoff()`，无需向接收线程提交读取，所以切换哪片较慢、在哪个线程读都没有作用。第二行会进入 `receives`。`_plans()` 根据实际分到的未命中块跳过已缓存的整页，仍要给尾块提供本请求可写的目标页。D 各片的 `Pool PD GET` 成功日志在第二行应能对上 `objects=1 bytes=1024`。第一行没有走 `_restore()`，因此不会出现一次写着 `bytes=0` 的同类日志。这里推演的是单组、无草稿、两片都命中同一完整页的成功分支。[分配后选择接收或释放](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/scheduler.py#L86-L118) · [按组筛选目标页和尾部](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L75-L121) · [释放、读取和成功日志](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L155-L207)

## 逐层传输与 Decode 端暂存

回到本章最初的单层口径，两页直连共 64 KiB。模型有多层时，P1 还可以按层把 KV 交给 D1。假设 D1 已经准备好目标页。P1 写好第 0 层可发送的 KV 后就可以提交传输，继续算后面的层。这样有机会缩短最后一层算完后的交接等待。Ascend 主干已有实验性的 Mooncake V2 逐层推送，D 等本次交接所需的发送端完成后才报告就绪。若前缀副本在 A 段，P1 从 A 读前缀仍走 rH2D。[Ascend 已合入的逐层推送 PR](https://github.com/vllm-project/vllm-ascend/pull/20940) · [两端的完成条件](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L65-L126)

**池化本身也可以逐层。** 现在只看 P0 写入共享 DRAM、P1 读回前缀这一段。回看上面两层普通 Attention 的 SQL 例子。固定一个缓存组、一个流水线阶段、一个存储 rank，两层各有 32 KiB 的前缀 KV。逐层 Store 路径给这个完整块建一个对象，按各层自己的字节范围写入。P0 写完第 0 层的 32 KiB，另一层还没写，P1 此时查这个对象会怎样？只有等两层写入并成功提交，这个 64 KiB 的块才会作为可复用的命中返回。实际偏移来自各层缓存布局。[对象组织与完整提交](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md#L43-L84)

<!-- MOBILE_FIGURE: ![逐层写入与提交的先后关系，窄屏版](../dist/assets/pool-layer-commit-mobile.svg) -->
![同一前缀块的两层先后写入。左侧 P0 生产 KV，中间的 Store 在整个对象提交后才向查询方报告命中。右侧 P1 按层读回，每层 Attention 等待本层 KV 到卡。箭头表示依赖，行距不表示用时。](../dist/assets/pool-layer-commit.svg)

命中以后，P1 可以分两次把数据取进显存。第 0 层的 Attention 只需等第 0 层的 32 KiB 就绪。若预取深度允许提前提交下一层，第 0 层计算时，第 1 层的读回就有机会推进。到了第 1 层，既要有上一层产出的隐藏状态，也要有本层读回的 KV。两件事里较晚完成的那件决定何时能开算。把这一例子扩大到 3 个块、2 个存储 rank 和 2 层时，按块和 rank 建对象是 `3 × 2 = 6` 个对象；每层单独建对象则是 `3 × 2 × 2 = 12` 个。两种计数下要保存的 KV 内容一样多。[预取深度与本层等待](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md#L57-L84)

若要把数据直接写到 D 的目标页，上游 vLLM 的 `MooncakeConnector` 有独立的逐层路径。P 和 D 都选 `transfer_mode="layerwise"`，D 提供目标缓冲后，P 可以趁后面的层还在计算时发出已就绪的块。D 仍要等所需传输全部完成。这个逐层实现于 2026 年 12 月合入，合入点要求直接使用该连接器。播放器里将池化与请求级拉取组合起来的 `MultiConnector` 配置不能直接套在这里。社区 RFC 讨论的消费确认与更细粒度回收仍需分别核对实现。[上游合入记录](https://github.com/vllm-project/vllm/pull/65613) · [配置、就绪与组合限制](https://github.com/vllm-project/vllm/blob/b54c779b/docs/features/mooncake_connector_usage.md#L43-L91) · [社区 RFC](https://github.com/vllm-project/vllm/issues/61787)

### 如果交接也经过共享池，D 还要取那个只有一个 token 的尾页吗？

Ascend 在 2026 年 12 月合入了实验性的 `LayerwisePoolConnector`。选用这条路径时，P 把完整块及交接所需的尾部数据发布到池中。Proxy 把请求的交接标识、协议与长度传给 D；D 按内容和布局找到自己需要的对象，从池中恢复。这个实现要显式启用，使用 MemCache 后端，两端需匹配缓存布局和 Store 分片配置。它让 P1 和 D1 可以复用池里的完整块，改变了播放器中“D1 从 P1 显存直接拉两页”的数据路径。[连接器的实现与条件](https://github.com/vllm-project/vllm-ascend/blob/6f33a7ea/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L143-L192) · [合入记录](https://github.com/vllm-project/vllm-ascend/pull/21000)

沿普通 Attention 块的接收代码复算一次。仍用 128 个位置一页、D 本地没有前缀的教学条件。R2 长 129，D 要留最后一个输入在本地重新计算，因此接收范围先到 `129 − 1 = 128` 个位置。位置 0～127 恰好填满一页。位置 128 的阈值单独开了下一页，D 这次可以跳过只含它的尾块，恢复整页前缀后再为阈值分配本地页并计算。若输入长 130，接收范围变为 129，位置 128 的 KV 已落进第二页。D 这次就需要读尾块，之后才有历史可用于重算位置 129。只差一个输入，所需对象就从「完整块」变成「完整块加尾块」。这段是按代码走读；这个快照中，用来保护交接对象的软固定接口还没有向底层发出实际请求。如果池空间紧张，对象可能在 D 取走前被淘汰，导致这次交接失败。[D 端接收范围与尾块分支](https://github.com/vllm-project/vllm-ascend/blob/6f33a7ea/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L35-L118) · [对象发布和淘汰限制](https://github.com/vllm-project/vllm-ascend/blob/6f33a7ea/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L73-L99)

<!-- DETAILS: 经过 Decode 机主机内存的两跳交接 -->

选用 `MooncakeD2RHConnectorV1` 时，D 的 Worker 可以先把 P 的 KV 拉入 D 机器注册的 Host 暂存区，再从这台机器的 DRAM 载入本卡 HBM。对应到前面的部署，数据依次经过 **P 机 B 上的 P1 显存 → Decode 机的主机暂存区 → 同一台 Decode 机上的 D1 显存**。第一跳从 P1 看是 D2rH，第二跳从 D1 看是同机 H2D。暂存区由 D 的 Worker 注册，服务于本次交接。若 D 的主机内存中已有有效副本，对应块就可省去第一跳，已有本地 HBM 前缀也可减少第二跳。第一跳完成后可通知 P 释放源页。所有依赖的 H2D 结束后，D 才解除 Host 页引用。[两跳与两级命中](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L161-L189) · [官方验证的硬件与模型](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#L969-L983)

![独立的 PD 两跳配置。图中的 P 机对应运行 P1 的机器 B。第一跳写入 Decode 机的主机暂存区，第二跳从暂存区读入 D1 的显存。](../dist/assets/kv-pool-d2rh-staging.svg)

回到单层的 129-token 请求。假设 D 的 DRAM 已留有第一块有效前缀，第二块缺失，D1 的 HBM 还是空的。在本例的整页传输条件下，第一跳从 P 只补第二块（32 KiB）。到了第二跳，D1 仍要把两块都搬进自己的 HBM（64 KiB）。两跳的完成信号各管一端，第一跳读完允许 P 释放源页，D1 要到第二跳结束才有可供 Attention 使用的两页。若只看一次跨机 READ 的字节量，就会漏掉 D 本机的 64 KiB 与这段等待。[D2RH 两级命中与页保留条件](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L161-L189)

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

以非逐层异步读为例，在 R2 的 P1 上用请求 ID、对象键与目标页配对 `batch_get_into_multi_buffers` 进入和返回、`get_finished()` 报回接收完成、请求继续调度以及第一个消费这些页的 Attention。如果 GET 更早返回，P1 开始处理 R2 的时间却没变，先查队列和调度时机。若 P1 提早做了第一次前向计算，客户端却没更早收到第一个输出，就看 D1 何时收齐 KV、何时开始计算。客户端 TTFT 与 P1 各阶段间隔分别在各自时钟上算，跨机绝对时间比较需要校准。两种副本位置对应的传输字节数都能按本例复算，哪段等待实际缩短仍需取同条件记录。[GET 与返回码](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L749-L778) · [异步非逐层的接收完成集合](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L917-L929)

### 本地已经命中，但要排队，R2 还值得等吗？

刚才固定 R2 去 P1，现在让同一条 SQL 补全有三种去向。仍用 129 个输入 Token、每页 128 个位置的普通 Attention。P0 显存有完整的前缀页，只用算末尾的阈值。P1 显存没命中，但在远端 Store 找到了同一块，需要取回 32 KiB，再算阈值。第三个实例 P2 从头计算。它的显存里没有这块，且本次关闭 Store 读取，因此会把 129 个位置全算一遍。三路使用相同模型，各自单独处理 R2，最后都把这次请求交给同一台 D1。[本地与额外外部命中长度](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L247-L325) · [把池中对象读进本地缓冲](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L748-L767)

假设对这一条请求，P 端排队、读回和前向依次进行。命中后读取前缀 KV 并计算最后一个位置用 1 ms，P2 从头算用 16 ms。P1 排队固定 4 ms，P2 到达即开算。为比较 P 端选路，把每条路线的 P→D 交接、D 首轮计算采样和返回合在一起固定为 6 ms。下图从客户端发出 R2 算到首个输出，不另计相同的入口开销；所有毫秒数用于手算，尚未在该部署上测量。

<!-- POOL_ROUTING -->

先保持 P0 排队 18 ms。P0 共用 `18+1+6=25 ms`。P1 若用 8 ms 取回，合计 `4+8+1+6=19 ms`，比 P2 的 `16+6=22 ms` 早 3 ms。把 GET 增至 11 ms，P1 与 P2 同为 22 ms；增至 12 ms，两者的先后就调过来了。这三次 P1 都复用同样的 128 个位置，差别落在等这份 KV 可读的时间上。

再把 P0 排队改成 15 ms，P0 也是 22 ms，GET 恰为 11 ms 时三路同时到达。一般地，设本地排队为 `q`，远端 GET 为 `g`，三路总时间依次为 `q+7`、`g+11`、`22` ms。本地与远端打平的条件是 `q=g+4`，两者是否也快过 P2，还要和 22 比。真实路由需要知道 R2 在哪个实例能复用多长前缀、队列要排多久、读回何时结束；原来四个 DP rank 的内置评分只读取其中一部分信息。[负载均衡与专家并行](负载均衡与专家并行.md)

<a id="pool-paths" data-section></a>
## 走 rH2D、D2rH 或 D2D 时，一页从谁的内存搬到哪里？

先把缩写里的字认全。H 表示主机内存（Host DRAM），D 表示设备显存（Device HBM），小写 r 表示另一台机器（remote）。在「D 机」这个叫法里，D 指负责生成的 Decode 实例；在「D2D」里，两个 D 指两块设备。箭头从**字节原来存放的位置**指向**新副本的落点**。例如 D1 发 READ 请求给 P1，命令从 D1 发出，KV 字节却从 P1 流入 D1。

| 想让哪段数据移动 | 怎样选这条路 | 谁等什么 |
| --- | --- | --- |
| P0 的 HBM → Store 的 DRAM，保存供下次复用的前缀 | 在 P 上配置 `AscendStoreConnector`，选 Mooncake 或 MemCache 并准备有容量的 provider。副本放在 P0 同机时是 D2H，放在远端时是 D2rH。 | 查找方要等对象发布可读。Master 或 MetaService 只处理元数据；它们所在的机器不必承载这个块。 |
| Store 的远端 DRAM → P1 的 HBM，读回旧前缀 | P1 连接同一池，角色允许 lookup，本地未命中且远端有完整匹配块。读回端点是 rH2D（RH2D）；若段在 P1 同机就变成 H2D。 | P1 先知道匹配了多少个位置，再等实际加载。非逐层路径等所需页，逐层路径可在本层就绪后消费本层。 |
| P1 的 HBM → D1 的 HBM，交接当前请求 | P、D 直连子项都用 Ascend `MooncakeConnectorV1`，P 为 `kv_producer`，D 为 `kv_consumer`。本章该实现由 D 拉。 | Proxy 传交接信息，D 分配自己的目标页；D 所需 READ 完成后才可用这些页。 |
| P1 的 HBM → D 机 DRAM → D1 的 HBM，分两跳交接 | P、D 两端改选 `MooncakeD2RHConnectorV1`，沿用 producer/consumer 的分工，D 预留可注册的主机暂存容量。 | 第一跳 D2rH 完成，D 可通知 P 释放源页。第二跳 H2D 完成，D 才能消费这些页。D 主机已保留的有效块能省第一跳，D 显存已有的有效前缀还能减少第二跳。 |
| P 发布完整块和尾部 → 共享 MemCache → D 恢复 | 两端显式使用实验性的 `LayerwisePoolConnector`，共享缓存命名与分片约定。 | P 等对象发布，然后 Proxy 转交协议和长度。D 等本次所需的各 rank 恢复完成，再重算最后一个输入位置。 |

真实传输还要区分**端点**和**中途是否暂存**。例如 Mooncake 的放置偏好只能影响对象优先落到哪个段；选了 Mooncake 或 MemCache 也不能从名字推出链路全程直达。先取该对象的实际副本位置，再结合已选 transport 和设备事件核对跨机拷贝。在远程 DRAM 之外选了 SSD 的部署，还要单独确认是否先从盘恢复对象。播放器固定使用驻 DRAM 的副本。[当前 Mooncake 放置、拓扑与双连接器](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L128-L168) · [Ascend D2rH 两跳配置与完成](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L173-L203) · [MemCache 交接时序](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L143-L193)

若第三台机器 C 单独贡献容量，R1 可由 A 上的 P0 经 D2rH 把旧前缀写到 C；R2 可由 B 上的 P1 经 rH2D 将它取回，再经 D2D 把本轮 KV 交给 D1。三种缩写可以出现在同一部署里，分别对应不同时间、不同来源的三次搬运。

<!-- POOL_TRANSFER -->

想验算默认结果，先把 R1 的写入排除，只跟 R2。单层的一页是 32 KiB。前缀在 A，P1 在 B，先跨机读 32 KiB；再直接交给 D1 两页，跨机 64 KiB，合计 96 KiB。换成 D 主机暂存且它已持有第一页，跨机合计变为 32＋32＝64 KiB。D1 显存仍为空，必须另搬同机 64 KiB。最后只换前缀放置，把它放在 B：第一笔 32 KiB 又从跨机栏移到同机栏。三次算的都是同一个 129-token 输入。

### 把直接交接改为两跳，要改哪个进程？

改 **P、D 两个模型服务** 的 `--kv-transfer-config`，使用同一套 D2RH 协议。下面两段 JSON 分别来自 P、D 的启动配置。官方给出验证的组合是 Atlas 850E 风冷超节点、UBoE 和 DeepSeek-V4-Flash，两端均为 DP4/TP1，链路用 `ASCEND_GLOBAL_RESOURCE_CONFIG` 中的 `comm_resource_config.protocol_desc` 选 `["uboe:device"]`。这段配置单独试验两跳；上面的播放器把前缀复用和 PD 交接分段计数。两跳与共享池同时装入同一个 `MultiConnector` 的组合，需要所用版本和拓扑的单独验证。[D2RH 两端配置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/Design_Documents/disaggregated_prefill.md#L190-L203) · [对应部署与代理](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#d2rh-deployment-on-atlas-850e-superpod-air-cooled-uboe)

```json
{"kv_connector":"MooncakeD2RHConnectorV1","kv_role":"kv_producer","kv_port":"36010",
 "kv_connector_extra_config":{"prefill":{"dp_size":4,"tp_size":1},"decode":{"dp_size":4,"tp_size":1}}}
```

```json
{"kv_connector":"MooncakeD2RHConnectorV1","kv_role":"kv_consumer","kv_port":"36020",
 "kv_connector_extra_config":{"d2rh_zmq_port":38100,"d2rh_scheduler_ready_port":38200,
 "prefill":{"dp_size":4,"tp_size":1},"decode":{"dp_size":4,"tp_size":1}}}
```

这里 D 的每个 worker 要注册容量约等于**本 worker 的设备 KV 缓存**的 pinned Host 池，另有对齐开销。若一台 D 机有四个本地 worker，每个设备 KV 缓存实际分配 12 GiB，主机仅此项就要容纳约 48 GiB 加对齐，还要给模型加载及其他进程留空间。不要用请求当时的 64 KiB 代替启动时的注册容量。示例中的 38100…38103 用于 D 调度器向各 worker 发起第一跳；38200…38203 用于上报 Host 就绪。第二组端口上的消息到了，也要等真正的 H2D，D 才能开算。[暂存容量的计算](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#L1019-L1035) · [控制端口与就绪信号](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md#L1209-L1246)

另一个容易搜到的开关是 `DS_ENABLE_REMOTE_H2D=1`。这是 **Yuanrong Datasystem** 的客户端选项，对应 worker 的 `--remote_h2d_device_ids`、大页准备与链路配置。HCCS 模式还要匹配服务端的 `--remote_h2d_link_type HCCS`、客户端的 `DS_RH2D_LINK_TYPE=HCCS`。Mooncake 与 MemCache 使用各自的段放置、内存注册与传输协议来实现远端读写；两种后端的启动命令见部署段落。[Yuanrong 启用条件与验证](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1584-L1659)

### D 要复用或保存生成的 KV，该改哪个开关？

固定 `0c99d3fc`，普通消费者没有设 `consumer_is_to_load` 时，调度器在发 Store 查询前就返回 `(0, False)`。`consumer_is_to_put` 与 `save_decode_cache` 控制不同的写入行为。当前 Ascend 快照 `c8c0106b` 已要求迁移，旧参数启动时报错：`enable_lookup` 控制是否查询（producer/both 默认开，consumer 默认关）；`save_decode_cache` 控制 D 保存完整 Decode 块（默认关）。D 启动保存时可补齐缺少的完整前缀祖先。新版 Mooncake/Memcache 在 D 使用 `use_layerwise` 要同时满足 `save_decode_cache=true`。不要拿旧 `consumer_is_to_put` 的行为推断新版在收到 Prefill 的那一刻就会存池。[旧版早退](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L264-L270) · [旧版参数](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1607-L1616) · [当前已合并迁移及边界](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1719-L1731) · [合并记录](https://github.com/vllm-project/vllm-ascend/pull/22713)

<a id="pool-bytes" data-section></a>
## 从一个 token 算到对象、地址片段和传输批次

单层普通稠密 K/V、每位置 K 与 V 各 1 个 64 维 BF16 头、每页 128。一个有效位置是 K 128 B + V 128 B = 256 B，一页 K 16,384 B，V 16,384 B。以单层、单存储 rank、非逐层的普通 Mooncake Store 为例，一个完整前缀对象的净数据 32,768 B。地址是指针，不在这 32,768 B 里再加一次。传给 Store 的一个对象键可对应两个不连续的设备片段；GET 的目标是调用端的地址，副本一侧两个片段的起点可由副本首地址 s 与 s+16,384 表示。

用 CPU 调用 Ascend 早期快照 `0c99d3fc` 的 `ChunkedTokenDatabase.prepare_value` 与相邻页分组函数，保留源码中的地址和长度计算。取教学基址 K=0x100000、V=0x200000、页表 [9,10]、各平面步长 16,384 B，区间 `[0,128)` 返回 `[0x124000,0x224000]` 与 `[16384,16384]`，物理页号 9。若只向 helper 提交 `[128,129)`，返回第 10 页两片段 `[128,128]`，合计 256 B。这证明该 helper 能计算部分区间；常规完整块保存策略仍可能不提交这个尾区间。

直接 PD 的同一个 129-token 请求，如限定全页、两页齐搬，目标 D [20,21] 和来源 P [9,10] 双边都相邻且无填充，则同一平面的两页能合成 32,768 B 一段，K/V 共 2 个描述符、总 65,536 B。改为 D [20,23]，或 D 页步长 16,640 B 而有效页长仍 16,384 B，相邻分组 helper 得到 K/V 合计 4 个 16,384 B 描述符，总载荷还是 65,536 B。Pool 的 R2 GET 是 32 KiB；P 向 D 交接是 64 KiB；同一用户请求的两次逻辑传输相加为 96 KiB，但落在哪条链路及协议总字节须单独记录。不要把 129×256 B=33,024 B 的**有效 KV**当作整页 PD 实际搬运。D2RH 两跳则分别计量，Host 命中一页、D HBM 全空时，第一跳 32 KiB，第二跳 64 KiB；两跳相加是内存搬运量，不能全记成跨机网络量。

Mooncake 对所选内存副本、非本地 memcpy 的 `submit_batch` 分支按每个 slice 构建 `TransferRequest`，`request.length=slice.size`，远端偏移按之前的 size 累加；多个 TransferRequest 可在一次 batch 里提交。D2RH 日志 `descriptors=len(src_list)`，`bytes=sum(length_list)` 给应用层提交口径。传输引擎/互连后面还可分片；若没有 transport 及原始 Trace 证据，不能认定 2/4 个描述符就是 2/4 个 NIC 包、RDMA WR 或 DMA 任务。[按 start/end、步长和布局算片段](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metadata.py#L477-L517) · [双端连续归并](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L4351-L4374) · [PD 提交长度](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1013-L1064) · [Store 批任务](https://github.com/kvcache-ai/Mooncake/blob/35f41d98/mooncake-store/src/transfer_task.cpp#L1212-L1241) · [D2RH 日志](https://github.com/vllm-project/vllm-ascend/blob/0c99d3fc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_d2rh_connector.py#L1676-L1690)

### 换成部署示例的 Qwen3-32B，一页还是 32 KiB 吗？

先读模型配置里的 KV 头。Qwen3-32B 有 64 层、64 个查询头、8 个 KV 头，`head_dim=128`。以普通 Attention、KV 固定 BF16、TP8 均分 8 个 KV 头、PP1、无上下文并行和额外缓存为条件，每卡每层只存 **1 个 KV 头**。仍假设块长为 128；真机请读取实际 block size 与 KV dtype。权重精度或查询头数都不能直接代入 KV 的公式。[模型发布方的配置](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)

| 计数范围 | 本例怎么算 | 容量 |
| --- | --- | --- |
| 单层、单 rank、一个位置 | K 和 V 两份 × 1 个本地 KV 头 × 128 维 × 2 B | 512 B |
| 单层、单 rank、一整页 | 128 个位置 × 512 B | 64 KiB |
| 64 层、单 rank、一整块 | 64 × 64 KiB | 4 MiB |
| 64 层、八个 rank、同一个逻辑块 | 8 × 4 MiB | 32 MiB |
| 本次 129 个有效位置，单 rank 全层 | 129 × 64 × 512 B | 4,128 KiB |
| 约定直连按两整页交接，单 rank 全层 | 2 × 4 MiB；8 rank 合计 64 MiB | 8 MiB / rank |

若只有一个这样的池副本，八个 worker 各贡献 1 GiB，单从 KV 净载荷算，8 GiB ÷ 32 MiB＝256 个完整块，相当于 32,768 个 token 位置。这是容量上界。对象索引、分配粒度、预留区、其他租户与副本都会改变实际可用容量；两个请求共享同一个前缀块，也不能把同一副本再扣一遍。

上表可以沿用到其他普通 Attention 模型：每个 rank 上把各本地层的「位置数 × 本地 KV 头数 × 每头维度 × 每元素字节 × K/V 两份」加起来。若 TP 超过 KV 头数而出现复制，要数该 rank 实际注册的头。MLA 缓存的潜变量、RoPE 分量、量化缓存的 scale、混合模型的滑窗组、递归状态或 MTP 草稿缓存，各有自己的张量和长度。先逐组列出 dtype、shape、页步长与有效片段，再求和；有些 MLA 布局的物理块之间还存在间隙。两边读写端必须使用兼容的布局版本。[Ascend 对带步幅 MLA 的存取与升级要求](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L55-L62) · [缓存布局与递归状态](KV缓存布局与递归状态.md)

<a id="pool-deployment" data-section></a>
## 怎样用 Mooncake 从一个 Master 跑到第一条 PD 请求？

先搭一个能跑完一条请求的 1P1D。P 是算提示词的服务，D 是接着生成的服务，客户端只访问代理。沿用本章的 Ascend 路线：P 端的 `AscendStoreConnector` 把完整前缀块写入 Mooncake Store，`MooncakeConnectorV1` 把本次请求的 KV 交给 D。这两个动作可以在同一服务里启用。只开前者就能复用其他实例存过的前缀，只开后者就能做直连 P/D。下面按 vLLM-Ascend 的同一份固定源码配置两个服务，普通整块传输，关闭 SSD 和逐层传输。[Ascend 的双连接器部署](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L275-L314)

| 谁运行在哪里 | 本例中持有什么 | 谁来找它 |
| --- | --- | --- |
| Master，一个进程，可以放在 P 机器 | 池中对象键、位置与分配元数据 | Store 客户端通过 50088 找它 |
| P0，独立的模型服务 | P 自己的 NPU KV 页。P 的每个 worker 还向同一池贡献一段主机 DRAM | 代理把提示词发给 8100。D 的直连 worker 按交接信息找 P |
| D0，独立的模型服务 | D 自己为当前请求分配的 NPU KV 页。本例让 D 贡献 0 字节池容量 | 代理把续写发给 8200。D 拉取缺少的页后开始生成 |
| 代理，一个 CPU 进程 | P、D 的 API 地址与本次请求的交接字段 | 客户端向 9000 发一个生成请求 |

P 本地的第 3 页、池中的一个前缀对象、D 本地的第 12 页可以保存同一段内容。三份的地址、所有者和释放条件各不相同。Master 记住对象位置；实际字节由注册该内存段的 worker 持有。D 为自己请求分的活跃 KV 页仍占用 D 的显存，即使其 Store 配置是 0。[Master 与数据段的分工](https://github.com/kvcache-ai/Mooncake/blob/78324efb/docs/source/deployment/mooncake-store-deployment-guide.md#L5-L23) · [Ascend 的注册容量与角色](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L590-L637)

### 第一步，先让两台机器找到同一个 Store

开始前先在两边服务实际使用的 Python 环境各记一次版本，源码安装还要记录 checkout 的提交。下文给的 Ascend 配置核对的是开发提交 `c8c0106b`。读到旧版的 `consumer_is_to_load` 等字段时，先按对应版本的角色参数表核对。[当前 Ascend 角色参数表](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1714-L1733)

```bash
python -m pip show vllm vllm-ascend mooncake-transfer-engine-npu
```

下面采用官方示例的 Qwen3-32B、TP=8、DP=1，两台 A2 RoCE 机器各有八张可用 NPU。模型和 tokenizer 必须是同一份，两台机器已准备好相配的 vLLM、vLLM-Ascend、驱动、固件、CANN 和 NPU Mooncake 包。按该版本的兼容表检查型号和软件，Mooncake 普通池化的最低版本是 0.3.11.post1，wheel 要求 glibc 至少 2.35。A2 RoCE 还要准备实际的互联接口、容器设备、`/etc/hccn.conf` 与足够的大页内存。A3 HCCS 和 950 系列各有独立的设备及链路配置。[软件与硬件约束](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L23-L40) · [容器及依赖检查](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L89-L121) · [按硬件区分的网络配置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L317-L348)

以下 `192.0.2.10`、`192.0.2.20` 是文档示例地址，执行前分别换为实际可互通的 P、D 地址。先在 P 机器开一个终端运行 Master，保留这个进程。另开终端确认 RPC 端口可达。所用 Mooncake Master 提供管理端口时，也可以从其 HTTP 接口核对就绪状态和已注册容量。[Ascend 给出的 Master 命令](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L199-L220) · [Master 管理端口与就绪字段](https://github.com/kvcache-ai/Mooncake/blob/78324efb/docs/source/deployment/mooncake-store-deployment-guide.md#L713-L752)

```bash
mooncake_master --port 50088 --enable_offload=false \
  --eviction_high_watermark_ratio 0.9 --eviction_ratio 0.1 \
  --default_kv_lease_ttl 11000 --client_ttl=120
```

```bash
export P_HOST=192.0.2.10 D_HOST=192.0.2.20
nc -vz "$P_HOST" 50088
curl -fsS "http://$P_HOST:9003/health"
```

接下来 P 和 D 各开一个服务终端，先在两个终端设置相同的 `P_HOST`、`D_HOST`，再分别执行对应的一行。把 `eth0` 换为当地 HCCL/Gloo 使用的接口，`MODEL` 可换成两边一致的本机模型目录。

```bash
# 两个服务终端都执行
export P_HOST=192.0.2.10 D_HOST=192.0.2.20
export MODEL=Qwen/Qwen3-32B NIC=eth0
```

```bash
# P 服务终端
export ROLE=kv_producer LOCAL_IP="$P_HOST" API_PORT=8100 KV_PORT=20001 LOOKUP=0 SEGMENT=1GB
```

```bash
# D 服务终端
export ROLE=kv_consumer LOCAL_IP="$D_HOST" API_PORT=8200 KV_PORT=20002 LOOKUP=1 SEGMENT=0
```

两个终端随后执行同一段。JSON 里相同的 `master_server_address` 把两边接入同一池。P 的 `1GB` 按每个 worker 计算，八个 worker 贡献 8 GiB DRAM；真正能存多少模型数据还要扣除分配开销。P 选用 1 GiB 是为了演示按卡计数，可按工作集增大。D 取 0 可以做客户端。若所有参与者都配置为 0，又没有独立的内存提供者，Master 虽然能启动，池里没有可供写入的 DRAM。[容量单位、覆盖配置与默认租户](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L128-L164)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
python3 -m pip show mooncake-transfer-engine-npu
export PYTHONHASHSEED=0 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HOST_IP="$LOCAL_IP" HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC" HCCL_SOCKET_IFNAME="$NIC"
export HCCL_INTRA_ROCE_ENABLE=1 MC_STORE_USE_HUGEPAGE=1
export MOONCAKE_CONFIG_PATH="$PWD/mooncake-$ROLE.json"
unset MOONCAKE_MASTER MOONCAKE_GLOBAL_SEGMENT_SIZE
cat > "$MOONCAKE_CONFIG_PATH" <<EOF
{"metadata_server":"P2PHANDSHAKE","protocol":"ascend","device_name":"",
 "master_server_address":"$P_HOST:50088","global_segment_size":"$SEGMENT",
 "prefer_alloc_in_same_node":true,"enable_ssd_offload":false,"tenant_id":"default"}
EOF
python3 -m json.tool "$MOONCAKE_CONFIG_PATH"
```

`P2PHANDSHAKE` 是这个传输配置中的握手方式，`50088` 是 Store Master 的 RPC 端口，`9003` 是这里查询的 Master 管理端口。稍后的两个模型 API、代理 HTTP 和 worker 握手端口各有自己的接收者。把它们都指向 Master 会把请求送错地方。

### 第二步，启动 P、D，再让代理转发一条请求

在刚才的 P、D 服务终端各执行同一段。第一个子连接器在 P 和 D 分别取得 `kv_producer`、`kv_consumer` 角色，并获知两边的并行规模；第二个子连接器选择 `backend=mooncake`。对当前版本的 AscendStore，P 默认可以查前缀并保存，D 默认关闭查池与 Decode 保存。若只为本次请求做直连，将 `KV_CONFIG` 改成第一个子连接器的 JSON，去掉第二个子连接器及外层 `MultiConnector` 即可。单独启用 Store 并让同一服务既 Prefill 又 Decode，则用 `{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0"}}` 启动该服务，客户端直接访问其模型 API。[Ascend 双连接器与 P/D 服务](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L348-L410) · [混部服务的单 Store 配置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L483-L513) · [Store 对角色的默认判断](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L102-L120)

```bash
KV_CONFIG=$(cat <<EOF
{"kv_connector":"MultiConnector","kv_role":"$ROLE","kv_connector_extra_config":{
 "connectors":[
   {"kv_connector":"MooncakeConnectorV1","kv_role":"$ROLE","kv_port":$KV_PORT,
    "kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},
                                 "decode":{"dp_size":1,"tp_size":8}}},
   {"kv_connector":"AscendStoreConnector","kv_role":"$ROLE",
    "kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"$LOOKUP"}}]}}
EOF
)
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name qwen3 --enforce-eager \
  --host 0.0.0.0 --port "$API_PORT" --tensor-parallel-size 8 --data-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 20 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 --kv-transfer-config "$KV_CONFIG"
```

`lookup_rpc_port` 的 0、1 填进本实例的 `ipc://…/lookup_rpc_port_…` 路径，供本地调度器与查找服务通信。`kv_port` 才是直连 worker 的握手基址。本例两台机器分开，TP8、DP1、PP1、PCP1，P 的八个 rank 依次使用 20001…20008，D 侧计算出的基址范围是 20002…20009；哪些端口实际监听由收发角色决定。传输引擎还有自己报告的 RPC 端口。部署时要核对两侧能互达的网卡与 worker 地址。若改成同机验证，API、握手范围、设备和本地查找套接字须按各实例重新分配。[本地 IPC 命名](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/lookup_key.py#L80-L96) · [worker 握手端口和传输引擎端口的计算](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L2252-L2275)

代理终端从同一份 vLLM-Ascend 源码根目录运行。先分别核对 P、D 是否列出 `qwen3`，再启动代理。这里显式把代理端口设为 9000。代理可部署在第三台 CPU 主机，本机验证时以下请求发往它的回环地址。

```bash
export P_HOST=192.0.2.10 D_HOST=192.0.2.20
curl -fsS "http://$P_HOST:8100/v1/models"
curl -fsS "http://$D_HOST:8200/v1/models"
python3 examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 9000 \
  --prefiller-hosts "$P_HOST" --prefiller-ports 8100 \
  --decoder-hosts "$D_HOST" --decoder-ports 8200
```

```bash
curl -fsS http://127.0.0.1:9000/healthcheck
curl -fsS http://127.0.0.1:9000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

这条短请求用于打通服务。Ascend 代理先向 P 索取一个生成位置，读取响应里的 `kv_transfer_params`，再用这份交接信息向 D 续写。D 的 `batch_transfer_sync_read` 读取 P 的远端页，写入自己分配的页。传输成功时 D 的日志包含 `KV cache transfer for request … took …`。借助交接中的请求 ID 能将两端事件对上。若只看见生成文本，还不能判断前缀对象是否已写入或从池中读回。[代理生成 P 请求](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L976-L1004) · [P 的参数进入 D 请求](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L1127-L1145) · [D 端读与成功日志](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1061-L1095)

### 第三步，分开验证池命中和本次 P/D 交接

要验证本章 R1/R2 的跨实例复用，再启动 P1：用另一组足够的设备，沿用 P0 的 `kv_producer` 配置、模型、tokenizer、租户与 Master，改为 P1 自己的 `LOCAL_IP`。例如第三台 NPU 主机地址为 `192.0.2.30`，在 P 的角色配置里改用 `LOCAL_IP=192.0.2.30`，仍可用端口 8100。`P_HOST` 保持 `192.0.2.10`，否则新生成的 JSON 会把 P1 指向另一台 Master。另起一个仅绑定 P1、仍绑定 D0 的代理，端口设为 9001。这样 R1 经 9000 固定到 P0，R2 经 9001 固定到 P1，无需猜两次请求被路由到了哪台 P。P1 的设备缓存起初是空的。先让 R1 的完整前缀成功进入池，再发 R2。[Store 的请求统计字段](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L346-L377)

```bash
# 第二个代理终端，P1_HOST 换成新的 P1；D_HOST 沿用 D0
export P1_HOST=192.0.2.30 D_HOST=192.0.2.20
python3 examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 9001 \
  --prefiller-hosts "$P1_HOST" --prefiller-ports 8100 \
  --decoder-hosts "$D_HOST" --decoder-ports 8200
```

在只运行这组请求的测试池中，可在发送前和两次请求之间查询 Master 指标。先看已注册的 `master_total_capacity_bytes`，再看 `master_key_count` 与 `master_put_end_requests_total` 是否随 R1 增长，并核对 `master_put_end_failures_total`。这些是全池计数，其他并发写入也会让数字变动；最后仍以 P1 对 R2 的查找和实际读回判断这条前缀能否复用。[Master 定义的容量、键数和写入结束计数](https://github.com/kvcache-ai/Mooncake/blob/78324efb/mooncake-store/src/master_metric_manager.cpp#L33-L140)

```bash
curl -fsS "http://$P_HOST:9003/metrics" | \
  grep -E '^master_(total_capacity_bytes|key_count|put_end_requests_total|put_end_failures_total)([ {])'
```

```bash
# 在两个代理都就绪后执行，公共前缀故意写得足够长
python3 - <<'PY'
import json
from urllib.request import Request, urlopen
prefix = "Read the following database schema. " * 256
for port, suffix in [(9000, "First query."), (9001, "Second query.")]:
    if port == 9001:
        with open("/dev/tty", "r") as terminal:
            print("确认 P0 已成功保存完整前缀块后按回车。", flush=True)
            terminal.readline()
    body = json.dumps({"model":"qwen3","prompt":prefix + suffix,
                       "max_tokens":8,"temperature":0}).encode()
    req = Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                  headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=180) as response:
        print(port, json.load(response)["choices"][0]["text"])
PY
```

对 R2 查 P1 的 `kvpool hit tokens` 与 `need to load`。P1 本地未命中、共享池存在完整前缀时，后者应大于零。准确数量取决于实际分词、块长、本地已算的长度和末块重算，需以这次日志为准。再看 D0 同次请求的直连传输记录。前者回答“哪些以前算过的输入得到复用”，后者回答“本次请求的哪台 D 收到 KV”。只在同一个 P 重复发送提示词，会混入本地显存命中。只检查 Master 是否存活，也无法证明 worker 已读回对象。若要归因性能，再固定路由和输入，对照关闭与开启池化的同条件数据。

<!-- DETAILS: 换成上游 vLLM GPU，该用哪个 MooncakeConnector？ -->


同名项目在两套实现里有不同的直连协议。上游 GPU vLLM 的这个固定版本中，`MooncakeConnector` 默认由 P 将 KV 写入 D 注册的页；`MooncakePullConnector` 由 D 主动拉，两个服务必须选相同名字。Ascend 前面的 `MooncakeConnectorV1` 使用自己的 NPU 实现。GPU 版直连示例只需 P、D、代理，不需要 Store Master。前置条件是可用的 GPU 互联与对应 CUDA 大版本的 Mooncake wheel；所引指南分别给出 CUDA 13 的 `mooncake-transfer-engine-cuda13` 和 CUDA 12 的 `mooncake-transfer-engine`。[上游直连协议、依赖与读写方向](https://github.com/vllm-project/vllm/blob/459c48f0/docs/features/mooncake_connector_usage.md#L9-L43)

下面在一台有两张适配 GPU 的机器上分别开三个终端，保持在同一个上游 vLLM 源码版本，使用公开模型。若跨机，P 和 D 的 `CUDA_VISIBLE_DEVICES` 改为各自本机的 GPU 索引，代理 URL 中的回环地址改为对端可达的地址，同时核对 bootstrap 与数据链路可达。

```bash
# P 终端
CUDA_VISIBLE_DEVICES=0 VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 \
  vllm serve Qwen/Qwen2.5-7B-Instruct --served-model-name qwen --port 8010 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'
```

```bash
# D 终端
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-7B-Instruct --served-model-name qwen --port 8020 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'
```

```bash
# 代理终端，从 vLLM 源码根目录启动
python3 examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --host 127.0.0.1 --port 8000 \
  --prefill http://127.0.0.1:8010 8998 --decode http://127.0.0.1:8020
```

```bash
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

这里 8998 是 P 的 bootstrap 端口，模型 API 是 8010 和 8020。上游代理向两端发同一 `transfer_id`，并把 `remote_bootstrap_addr` 与 `remote_engine_id` 交给 D。若 GPU 也要启用共享池，用这一版官方的组合：另起 Store Master，两边用同一 `master_server_address` 配有正容量的内嵌内存段，或接入独立容量提供者。两端使用 `MultiConnector` 把 `MooncakeConnector` 放在第一位、`MooncakeStoreConnector` 放在第二位。官方 P 示例中第二项用 `kv_both` 以读写前缀，D 用 `kv_consumer`。若设置 `reuse_pd_transfer_engine: true`，Store 会复用同一 worker 中直连连接器创建的引擎，故子连接器顺序有意义。这套 GPU 配置由上游 vLLM 提供；Ascend 请用前面的 `AscendStoreConnector` 与 `protocol:"ascend"`。[GPU 启动脚本及三个端口角色](https://github.com/vllm-project/vllm/blob/459c48f0/examples/disaggregated/mooncake_connector/run_mooncake_connector.sh#L157-L195) · [GPU 代理的两类请求](https://github.com/vllm-project/vllm/blob/459c48f0/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py#L250-L304) · [GPU Store 拓扑、容量与 Master](https://github.com/vllm-project/vllm/blob/459c48f0/docs/features/mooncake_store_connector_usage.md#L23-L79) · [同版 GPU 双连接器配置与顺序](https://github.com/vllm-project/vllm/blob/459c48f0/docs/features/mooncake_store_connector_usage.md#L95-L160)

<!-- /DETAILS -->

本节启动参数、代理解析、请求字段及默认角色按固定源码核对。给出的容量和端口用于复现实验条件；尚未在这里给出的完整 GPU 或 NPU 拓扑上实机跑通服务，也没有执行关闭／开启池化的性能对照。

<a id="pool-memcache" data-section></a>
## 部署 MemCache 时，谁分配主机内存，谁把 KV 写进去？

AscendStoreConnector 的 `backend: "memcache"` 选中 **Ascend MemCache Hybrid**。Worker 从 Python 模块 `memcache_hybrid` 导入 `DistributedObjectStore`，按本地可见设备号初始化；只查元数据的客户端可以省掉底层数据面初始化。MemCache 管理键及缓存副本，MemFabric Hybrid 提供它依赖的跨机内存传输能力。开源社区另有使用文本或二进制网络协议的通用对象缓存 memcached；本路径需要的 Python 模块、NPU 缓存地址 API、MetaService、LocalService 均来自 Ascend。Mooncake 是同一个连接器可另选的后端。UCM 走自己的 `UCMConnector` 和 Store Pipeline，有独立的依赖和配置。[实际导入和初始化](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L398-L452) · [官方后端表与相应依赖](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L14-L53) · [Motor 的 UCM 与共享池路径](https://github.com/Ascend/MindIE-Motor/blob/06645a10/docs/zh/user_guide/features/inference_scheduling/kv_cache_store/README.md#L54-L64) · [通用 memcached 的协议](https://docs.memcached.org/protocols/)

沿同一个 129-token 请求，在本章单层教学模型里一整块 32 KiB。普通整块保存时，框架提供对象键、一组本机各层的 KV 地址和长度，后端调 `batch_put_from_layers(..., COPY_L2G)` 把选中的完整对象送进全局池。P1 普通读用 `batch_get_into_layers(..., COPY_G2L)`，将池中数据读入 P1 本机的 KV 缓冲。在 P0 所在机器提供 DRAM、副本也在那里时，P1 这一段数据流为远端 DRAM→P1 设备；若副本在 P1 同机，变成同机读。实际物理路径还取决于部署所选协议、可用链路和缓冲注册，单看 COPY_G2L 不能断定每次都跨机。这次读取为了给 P1 前向补历史，常规 MultiConnector 的 D1 仍另向 P1 取本轮 KV。[普通 GET](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L694-L729) · [普通 PUT 方向](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L739-L784) · [P/D 与 Store 双连接器](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L989-L1022)

逐层流转有自己的完成条件。MemCache 的 GVA 路径为块分配全局缓冲，P 的各层往这个对象的不同区间写入。P0 的某个层已经写完时，只能证明那一段字节已到。读方按对象的可读性取得地址，分层读回，每一层在消费前等自己的就绪事件。在可复用的固定共享对象 I/O 路径中，完成所有计划写入后才由 `batch_write_finish` 发布；中途撤销的对象不能当成完整块命中。只把普通池化的 `use_layerwise` 改为 `true`，仍由 P 自己读取历史。共同约束是 Decode 使用逐层 Store 需要 `save_decode_cache=true`。另选池内交接 `LayerwisePoolConnector` 才把 **本次请求的** 完整块和需要交接的尾块作为 P→池→D 的交接协议；#21000 于 12 月 9 日合入，需显式启用，用于防止交接对象被淘汰的软固定接口尚未调用底层 SDK。如果池容量不足，D 读取前对象就可能被淘汰。部署时要分别确认前缀复用和经池交接的支持条件。[逐层 GVA 与读租约](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py#L174-L205) · [逐层 Worker 等待](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1750-L1771) · [普通逐层写完末层后发布](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L786-L817) · [逐层 G2L 拷贝](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L1101-L1115) · [共享对象 I/O 的写入、提交及中止](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_io.py#L223-L310) · [池内交接的尾页与逐层约束](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L73-L104) · [合入记录](https://github.com/vllm-project/vllm-ascend/pull/21000)

### 先让两个实例读同一个池

最小演示可以先用**两个混部实例、一个共享 DRAM 池**。把同一模型的两次请求分别发给 A、B，第二次增加或替换末尾输入，避开 A 的实例内前缀命中。这一试验不需要 PD Proxy。要单独验证 PD，再按官方脚本给 P/D 都组合 MooncakeConnectorV1 与 AscendStoreConnector，并启动 Proxy。本例选同一 A3 HCCS 域、LingQu ≥1.5、已正常运行 vLLM-Ascend 的匹配 CANN/驱动与设备挂载。使用 DRAM，不开 SSD。先保留单卡装得下模型所需的显存、满足 provider 分配与注册的可用大页，再分配池；页粒度及实际容量依宿主配置。可先查 `npu-smi info`、`ls /proc/ka/rsv_mem/` 和 `cat /proc/ka/rsv_mem/1GB_gran/allocated`（A3 内存语义 HDK）。命令作部署骨架，须按现场指定监听地址、空闲端口、可见设备和模型路径。[A3 独立 provider 的强制条件](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1139-L1195) · [硬件兼容表](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1746-L1754) · [按机器检查大页](https://github.com/Ascend/MindIE-Motor/blob/06645a10/docs/zh/user_guide/features/inference_scheduling/kv_cache_store/memcache.md#L27-L39)

**第一步。** 每个节点在对应推理环境内装 MemFabric，再装 MemCache。取配套 SDK 随包的 conf 作为底稿，保留集群规定的 TLS、证书和鉴权项。下面用 `10.0.0.10` 表示 A 可被 B 访问的 MetaService 地址。下列 conf 只列需要对齐的项。两个包的 1.3 门槛适用于所查 vLLM-Ascend 主线。[安装与示例 conf](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L821-L915)

```bash
python -m pip install "memfabric-hybrid>=1.3.0"
python -m pip install "memcache-hybrid>=1.3.0"
python -m pip show memcache-hybrid
```

**第二步。** A 节点的 `mmc-meta.conf` 同时指定元数据 API（5000）、ConfigStore（6000）与指标（本例 8300，预留 8000 给模型 API）。一份非 HA 的官方启动命令启动 MetaService；MemCache 公开实现的启动函数同时以 server 模式创建 ConfigStore。B 的 worker 用 5000 联系对象管理，用 6000 建立底层共享内存配置。只把 5000 写对不够。[MetaService 如何创建 ConfigStore](https://github.com/Ascend/memcache/blob/14b4e35e/src/memcache/csrc/meta_service/mmc_meta_service.cpp#L43-L80) · [Meta 与 Local 的 conf 键](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L840-L900)

```ini
ock.mmc.meta_service_url = tcp://10.0.0.10:5000
ock.mmc.meta_service.config_store_url = tcp://10.0.0.10:6000
ock.mmc.meta_service.metrics_url = http://10.0.0.10:8300
```

```bash
export MMC_META_CONFIG_PATH=/srv/kvpool/mmc-meta.conf
python -c "from memcache_hybrid import MetaService; MetaService.main()"
```

**第三步。** 在 A、B 各准备两份 Local 配置。两份都含下面各项。provider 文件 `mmc-provider.conf` 另写 `ock.mmc.local_service.dram.size = 4GB`；引擎文件 `mmc-worker.conf` 必须显式写 `ock.mmc.local_service.dram.size = 0GB`。4 GB/节点是演示容量，现场按注册资源重算。`world_size` 是全池 LocalService 数量**上限**。本例统一填 32，为后面的 TP8 两端各 8 个 Worker 和 2 个 provider 留足名额。A、B 两机的 provider 和 worker 配置都要填相同的值。[LocalService 字段与单位](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L887-L901) · [A3 worker 零容量校验](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L74-L96)

```ini
ock.mmc.meta_service_url = tcp://10.0.0.10:5000
ock.mmc.local_service.config_store_url = tcp://10.0.0.10:6000
ock.mmc.local_service.world_size = 32
ock.mmc.local_service.protocol = device_sdma
ock.mmc.local_service.max.dram.size = 4GB
ock.mmc.local_service.hbm.size = 0GB
ock.mmc.local_service.storage.enabled = false
```

这里有三个容易混淆的数。两台机器各有 1 个 provider，各贡献 4 GiB，池中注册的 DRAM 合计 8 GiB。两个单卡引擎各有 1 个 Worker，若每个 Worker 启动一个 LocalService，加上 provider 一共用掉 `2+1+1=4` 个名额。改成 P、D 各 TP8、DP1、PP1 时，同样的两份 DRAM 要服务 `2+8+8=18` 个 LocalService。此时 `world_size=16` 就不够了，即使池里的 KV 一块都没存。这里按示例进程数估算，现场还要数上同池的其他 LocalService。已连接后修改这个上限需要重启 Meta，所以先在独立测试池规划好再启动。[数量上限和重启条件](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L891-L897) · [provider 与引擎如何合计](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1142-L1148)

A、B 分别在已加载本机 CANN 环境的终端启动独立 provider，保留进程；这里的设备 0 是该进程能看到的本地 ID。

```bash
export MMC_LOCAL_CONFIG_PATH=/srv/kvpool/mmc-provider.conf
export ASCEND_ENABLE_USE_FABRIC_MEM=1
python - <<'PY'
from memcache_hybrid import DistributedObjectStore
from threading import Event

store = DistributedObjectStore()
code = store.init(0)
if code:
    raise RuntimeError(f"provider initialization failed: {code}")
print("MemCache provider ready", flush=True)
Event().wait()
PY
```

**第四步。** 两个 provider 已成功注册非零 DRAM 后，A、B 各在新终端启动一个混部实例。每台若端口空闲均可使用 8100。给 `MODEL_PATH` 设置同一模型的本地路径；保留完全相同的分词、缓存布局及并行配置，避免对象键或页规格不同。

```bash
export MMC_LOCAL_CONFIG_PATH=/srv/kvpool/mmc-worker.conf
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
: "${MODEL_PATH:?set MODEL_PATH to the same local model on both nodes}"
vllm serve "$MODEL_PATH" --port 8100 --served-model-name pool-demo \
  --enforce-eager --tensor-parallel-size 1 --enable-prefix-caching --block-size 128 \
  --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}'
```

约束随硬件和部署栈而变。裸 vLLM-Ascend 当前指南支持混部及 PD 分离，A2 RoCE 推荐 `device_rdma`，A3 HCCS 为 `device_sdma`，950PR/950DT 的 UB/UBOE 分别有 `device_urma`、`device_uboe`；不能把本例 `device_sdma` 原样搬到 A2。指南另要求 A3 独立 provider 在 vLLM 之前启动，并保留 `max.dram.size`，worker 的 DRAM/HBM 均为零且关闭本地 SSD。若走 **MindIE Motor 管理的部署**，其快照仅列 PD 分离的 vLLM 引擎，A2 inprocess、A3 可选 inprocess/standalone（推荐后者）、950 指定 Device UB 独立 K8s pod 可选 standalone 纯 DRAM。这个表描述 Motor 镜像和工作负载模板；两个指南的 A3 默认条件须随部署版本分别引用。老的 `MindIE-LLM` 产品栈以 `kvPoolConfig.backend/configPath` 选插件，不能把它的 JSON 替换 vLLM 的 `kv_transfer_config`。[Ascend 后端范围](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L21-L53) · [协议与硬件](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L889-L898) · [Motor 版本化约束](https://github.com/Ascend/MindIE-Motor/blob/06645a10/docs/zh/user_guide/features/inference_scheduling/kv_cache_store/memcache.md#L15-L25) · [MindIE-LLM 接口](https://github.com/Ascend/MindIE-LLM/blob/ec48dcdc/docs/zh/user_guide/feature/kv_cache_pool.md#L24-L36)

**验证。** 先给 A 发第一条请求，等它把 KV 写入池。确认 B 本地没有这段前缀后，再给 B 发送共享整块前缀的新请求。先比较两次请求的输出与非池化基线、确认 token ID 和整块边界。固定源码的排障指南建议看第二次的 `vllm:external_prefix_cache_hits_total` 与 `vllm:ascend_store_load_get_keys_total` 两个计数的增量，再看 GET 返回和目标页可读；只看本地命中或首字变快不足以确认远端命中。若 B 尝试连 `127.0.0.1:6000`，先查是否把 worker 配置中的 `local_service.config_store_url` 写成 Meta 里的 `meta_service.config_store_url`。若 worker 初始化成功却找不到可存放对象的空间，核对 provider 进程及其注册；当前 worker 启动检查并不验证 provider 已存在。若 SDK 提供 Meta 段 API，可以用 `/get_all_segments`、`/query_segment` 检查实际注册的 DRAM。若 RoCE/HCCS 传输报错，再检查路由、网口、驱动、内存注册；控制面可达不能证明数据面已打通。[诊断与指标](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md#L156-L181) · [6000 端口错误的原因](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md#L287-L304) · [实际 provider 检查](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1174-L1193)

下列两条 HTTP 请求供实验使用。选普通全量 Attention 模型，词表中存在下面的 ID，服务启动日志中的有效匹配粒度为 128。用原始 token ID 可固定相同的头 128 个位置；开始时，两个独立实例的本地缓存中都不能有这段前缀。将 `A_ENDPOINT`、`B_ENDPOINT` 指向对应实例，只在 A 的 PUT 已完成后发送给 B。代码每次执行只发一条，避免把同步等待写成一个固定 sleep。

```python
# request_pool.py
import json
import sys
from urllib.request import Request, urlopen

endpoint, last_token = sys.argv[1], int(sys.argv[2])
payload = {"model": "pool-demo", "prompt": list(range(1000, 1128)) + [last_token],
           "max_tokens": 1, "temperature": 0}
request = Request(endpoint.rstrip("/") + "/v1/completions",
                  data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=120) as response:
    result = json.load(response)
print(result["usage"], result["choices"][0]["text"])
```

```bash
python request_pool.py "$A_ENDPOINT" 2000
# 等 A 的 Store 写入完成，并记录 B 的 /metrics 初值
python request_pool.py "$B_ENDPOINT" 2001
curl -fsS "$B_ENDPOINT/metrics" | grep -E 'external_prefix_cache_hits_total|ascend_store_load_get_keys_total'
```

预计两个请求各 129 个输入，B 的普通整块复用上限为 128；若上报 `usage.prompt_tokens` 不吻合，先校验服务的模板/特殊 token 处理。两个请求的末尾不同，比较正确性时应各自与相同输入的无池化结果对照。命中、计数单位与数量须根据返回的 metrics HELP 标注分别读取。[匹配粒度、哈希与零命中核查](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md#L428-L439)

<a id="pool-memcache-pd"></a>
### 从 A2 Mooncake 示例改成 A3 HCCS + MemCache 的 P/D 部署

以固定 vLLM-Ascend 主线 `c8c0106b` 为准。选两台同一 HCCS 域内、能通过已配置链路互通的 A3，P 的可达主机地址为 `10.0.0.10`，D 为 `10.0.0.11`。MetaService 和 Pull Proxy 可放 P 主机，占用不同端口。下面假设每台只开一个服务进程组，模型在每台的一张卡上能运行，故取 DP1/TP1。推荐按自身模型和拓扑选卡；修改 TP 后要在 P、D 的两份 JSON 中一起改相应数字。示例未经本项目 A3 真机执行。[原始 PD 启动配置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L922-L1045)

| A2 教程中已有的组件 | 换成这个 A3 例子后怎样处理 |
| --- | --- |
| 模型、tokenizer、块长与共享前缀 | 两边一致，启用前缀缓存，固定 `PYTHONHASHSEED=0`。模型选一个后端支持的普通全量 Attention 模型。示例仍取单页 128 个位置。 |
| P/D 实时拉取 | 保留 `MooncakeConnectorV1` 和它的 NPU Transfer Engine 依赖、Pull Proxy。在配套镜像检查 `python -m pip show mooncake-transfer-engine-npu`。Store 切换到 MemCache 后，这一条 P→D 的数据读取仍需要 Mooncake。 |
| 共享 Store | 用 `AscendStoreConnector` 的 `backend=memcache`。这套池不启动 `mooncake_master`，也不依赖旧 `MOONCAKE_CONFIG_PATH` 的 Store 配置。换成 MemCache 的 Meta + ConfigStore 和两个 provider。 |
| A2 的 RoCE 配置 | A3 HCCS 分支设置 `ACL_OP_INIT_MODE=1` 和 `ASCEND_ENABLE_USE_FABRIC_MEM=1`，MemCache LocalService 选 `device_sdma`，要求 LingQu ≥1.5。A2 RoCE 的 `HCCL_INTRA_ROCE_ENABLE=1` 和 `device_rdma` 不是本例的 HCCS 配置。若现场实际用 A3 RoCE，须按指南对应分支选卡、网口及协议。 |
| HTTP、握手、元数据地址 | `--host` 是本角色 HTTP 的监听地址；`VLLM_HOST_IP` 是本机向对端通告的可达 IP。P 用自己的地址，D 用自己的地址。两者的 MemCache conf 却都要指向 **同一** Meta 主机；只改 HTTP bind 不能修复握手错用回环地址。 |

按实际使用的 A3 互联分支核对网卡与设备映射。[A2/A3 链路分支](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L963-L981) · [MemCache 协议映射](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L887-L901) · [MooncakeConnectorV1 获取侧信道 IP](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1785-L1796) · [上游 get_ip 取值顺序](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/utils/network_utils.py#L51-L68)

**先让池能提供容量。** 沿用上一小节的 MemFabric/MemCache ≥1.3、已配置设备/大页与配套 SDK 的两份 Local conf。本例 Meta 文件填 `ock.mmc.meta_service_url=tcp://10.0.0.10:5000`、`ock.mmc.meta_service.config_store_url=tcp://10.0.0.10:6000`、`ock.mmc.meta_service.metrics_url=http://10.0.0.10:8300`。P、D 两机的 provider 与引擎文件都填同一 5000 地址，并写 `ock.mmc.local_service.config_store_url=tcp://10.0.0.10:6000`。不要在 **Local** 文件中误用 `meta_service.config_store_url`，否则可能退回 127.0.0.1:6000。四份 Local 配置的 `world_size` 是同一个能覆盖全池的上限，`max.dram.size` 至少要等于单个 provider 提供的最大内存容量，例如各给 4GB 时两份均选 4GB 或更高；provider 的 `dram.size=4GB`，worker 的 `dram.size=0GB`、`hbm.size=0GB`、`storage.enabled=false`。本例均关闭 SSD。先在 A 启动 Meta，再在 A、B 各启动 provider，看到非零段容量后启动两个模型服务。[Meta 启动与配置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L840-L915) · [独立 provider 和零容量 worker](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1139-L1195)

provider 使用哪个设备？官方的 A3 指南将 provider 与推理进程分开，在每个服务节点另开终端执行 `DistributedObjectStore().init(0)`，明确 0 指 provider **进程内可见**的 NPU 编号。同一份指南的 TP8 引擎示例将 0–7 全部暴露给引擎，没有要求另留一张专用卡。另一个标为配置验证的 A3 示例在单台 16 卡上由 P 占物理 0–7、D 占 8–15，同时在该服务主机启动 provider。这些证据支持“独立进程不等于专属物理卡”。为复现时可显式记录两进程的 `ASCEND_RT_VISIBLE_DEVICES`、容器透传、设备映射和 `store.init()` 的返回码；若容器有不同的透传或隔离策略，`init(0)` 不自动证明二者是同一物理卡。以上是官方配置证据，未获得项目在用户设备上 provider 与 rank 0 同卡的运行或性能数据。[引擎可见卡](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L936-L947) · [provider 设备号语义](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1143-L1183) · [16 卡拓扑和 provider](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/tutorials/models/Qwen3.5-397B-A17B.md#L1435-L1461)

**P 和 D 分别保存下面的文件。** 两份配置都关闭逐层 Store，以便和前文完整块的算例直接对应。P 要对后续请求查询池，因此显式指定 `enable_lookup=true`。D 按本章默认基线只从 P 接手这次请求，关闭 `enable_lookup` 和 `save_decode_cache`。`lookup_rpc_port` 的 "0"/"1" 沿用官方角色示例；不是 5000/6000 的替代项。[两个子连接器及角色](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L944-L959) · [配置 JSON](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L989-L1022) · [读写开关](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1714-L1733)

`/srv/kvpool/p.json`：

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "connectors": [
      {"kv_connector": "MooncakeConnectorV1", "kv_role": "kv_producer", "kv_port": 20001,
       "kv_connector_extra_config": {"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}},
      {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer",
       "kv_connector_extra_config": {"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false,"enable_lookup":true}}
    ]
  }
}
```

`/srv/kvpool/d.json`：

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "connectors": [
      {"kv_connector": "MooncakeConnectorV1", "kv_role": "kv_consumer", "kv_port": 20002,
       "kv_connector_extra_config": {"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}},
      {"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer",
       "kv_connector_extra_config": {"backend":"memcache","lookup_rpc_port":"1","use_layerwise":false,"enable_lookup":false,"save_decode_cache":false}}
    ]
  }
}
```

将下面的脚本保存为 `run-role.sh`。默认使用刚才的双连接器和单卡配置，后面做池内交接时再换用 `pool-p` 和 `pool-d`。使用当前 vLLM-Ascend 镜像已配置的 CANN/ATB 环境，必要时先按实装路径 source 配套的 `set_env.sh`。安装地址由相同 Python 环境中的包定位。`p`、`d` 各用一张可见卡，`pool-p`、`pool-d` 各用八张卡。设备号依本机映射填写。

```bash
#!/usr/bin/env bash
set -eu
: "${MODEL_PATH:?set MODEL_PATH to the same checkpoint on both hosts}"
role="${1:?usage: run-role.sh p|d|pool-p|pool-d local-ip}"
export VLLM_HOST_IP="${2:?set a reachable IP for this node}"
case "$role" in
  p|pool-p) api_port=8100 ;;
  d|pool-d) api_port=8200 ;;
  *) exit 2 ;;
esac
case "$role" in
  pool-p|pool-d)
    tp=8
    export VLLM_USE_V2_MODEL_RUNNER=1
    : "${ASCEND_RT_VISIBLE_DEVICES:?set eight visible device IDs for TP8}"
    ;;
  *) tp=1; export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}" ;;
esac
export ACL_OP_INIT_MODE=1 ASCEND_ENABLE_USE_FABRIC_MEM=1 PYTHONHASHSEED=0
export MMC_LOCAL_CONFIG_PATH=/srv/kvpool/mmc-worker.conf
mmc_lib=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("memcache_hybrid").origin).parent / "lib")')
py_lib=$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export LD_LIBRARY_PATH="$mmc_lib:$py_lib:${LD_LIBRARY_PATH:-}"
vllm serve "$MODEL_PATH" --served-model-name pool-demo \
  --host "$VLLM_HOST_IP" --port "$api_port" --tensor-parallel-size "$tp" \
  --enforce-eager --enable-prefix-caching --block-size 128 \
  --kv-transfer-config "$(cat "/srv/kvpool/$role.json")"
```

```bash
# P 节点，在前台保持进程
bash run-role.sh p 10.0.0.10
# D 节点的另一个终端
bash run-role.sh d 10.0.0.11
```

待从 Proxy 节点访问 P、D 各自的 `/health` 均成功之后，启动同一个 Pull Proxy。下面显式把代理口选作 8000，避免猜默认值；固定脚本的默认值实际上是 9000。将 `ASCEND_REPO` 指向本机和推理镜像匹配的 vllm-ascend checkout。

```bash
curl -fsS http://10.0.0.10:8100/health
curl -fsS http://10.0.0.11:8200/health
python "$ASCEND_REPO/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py" \
  --host 10.0.0.10 --port 8000 \
  --prefiller-hosts 10.0.0.10 --prefiller-ports 8100 \
  --decoder-hosts 10.0.0.11 --decoder-ports 8200
```

P、D、Proxy 各独立监听；Meta metrics 的 8300 也单独保留。请求发到 `http://10.0.0.10:8000/v1/completions`。若只有一个 P，连续两次都发代理可能由 P 本地缓存命中。要证明共享池命中，可另用布局相同、本地没有该前缀的 P，或使用前面的混部对照。端口基数、派生握手端口和 lookup RPC 依固定版本检查，先确认没有其他服务占用。[Proxy CLI 含默认端口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L820-L834) · [不同端口职责与冲突提示](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1714-L1743)

**如何快速验证共享池能否读写？** 可以省下 MooncakeConnectorV1、P/D 握手和 Proxy，改成各自能直接响应的 A、B 两个混部 `kv_both` 实例，与上节一样用单个 AscendStoreConnector。先在 A 保存 128 个共同 token 加不同末尾输入形成的完整块，待 PUT 已完成，再让本地没有该前缀的 B 请求同一前缀。发第二条前后分别保存 B 的 `/metrics`（不能只读进程启动以来的累积值）；核对 `vllm:external_prefix_cache_hits_total` 和 `vllm:ascend_store_load_get_keys_total` 都有增量，客户端返回也与同一输入的无池化对照相符。Meta 端先检查 `memcache_total_capacity_bytes` 非零、观测窗口中 `memcache_alloc_failures_total` 无新增。若验证的是两个混部实例，P→D 的传输仍未经该测试。[官方验收指标与按层排查](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md#L156-L177) · [健康池仍零命中的分类](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md#L428-L441)

<a id="pool-handoff"></a>
### 要让本次 PD 也经过 MemCache，两个模型进程怎么配？

先完成 MemCache 的 MetaService、容量提供者和两个引擎的零容量客户端配置。在源码快照 `c8c0106b`，两端直接选择 `LayerwisePoolConnector`，替换普通「P2P 直连＋共享前缀」的两个子项。下面固定 P、D 均为 TP8、PP1，两个方向的上下文并行度都是 1，同一模型权重和缓存布局，使用这个源码配套的 ModelRunnerV2。把各自 JSON 交给本机 `--kv-transfer-config`。本例让 P 加 `--enforce-eager`，按层复制、收尾时发布。D 按请求恢复本次交接所需的对象。连接器名中有 Layerwise，D 的 PD 接收依然要等各分片都完成。可以回到[两个 D 分片的演算](#pool-handoff-clock)看准入条件。[实际参数校验](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py#L87-L152) · [部署约束与所需上游接口](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L175-L201)

P 端保存为 `/srv/kvpool/pool-p.json`。

```json
{"kv_connector":"LayerwisePoolConnector","kv_role":"kv_producer",
 "kv_connector_extra_config":{"backend":"memcache","cache_prefix":"demo-weights-r1",
 "store_tp_size":8,"lookup_rpc_port":"0","load_async":false,"use_layerwise":true}}
```

D 端保存为 `/srv/kvpool/pool-d.json`。

```json
{"kv_connector":"LayerwisePoolConnector","kv_role":"kv_consumer",
 "kv_connector_extra_config":{"backend":"memcache","cache_prefix":"demo-weights-r1",
 "store_tp_size":8,"lookup_rpc_port":"1","load_async":false,"use_layerwise":false}}
```

这组 TP8 实验和前面的单卡实验各自独立。先核对两端导入的 vLLM 都已包含所需 StoreLayout 和缓存规格接口。使用支持八路张量并行、两端一致的因果全量 Attention 模型和未量化 KV，按实际卡号修改可见设备列表。假设 8100、8200、8000 均空闲，Meta 和两个 provider 已经就绪。在两台机器分别设置好 `MODEL_PATH`，把上面的两个 JSON 放在各自的主机上，沿用 `run-role.sh`。[上游接口依赖](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L179-L203) · [可用缓存规格检查](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py#L172-L206)

```bash
# P 机，另检查 pool-p.json 中是 kv_producer
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash run-role.sh pool-p 10.0.0.10

# D 机的另一个终端，pool-d.json 中是 kv_consumer
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash run-role.sh pool-d 10.0.0.11
```

两个服务健康检查通过后，沿用[上节的代理启动命令](#pool-memcache-pd)。代理还走之前的 HTTP 接口。发送完整输入时把生成上限设到大于 1，便于观察 D 接手后的生成。先从 P 的 `Pool PD handoff` 日志核对提示长度，再按同一请求的各 D rank 日志核对 `Pool PD GET` 的对象数和字节数。本例有八个分片，不能套播放器两片的总字节。真实模型要代入本地层数、KV 头数和宽度。[生成交接字段和日志](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/scheduler.py#L197-L226) · [校验每个对象后记录 GET](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/worker.py#L172-L202)

**把 P 改成非逐层时**，在 `pool-p.json` 里将 `use_layerwise` 改为 `false` 并重启对应的测试服务。D 的 `background_pd_receive` 默认是 `true`，要看「当前执行线程」分支，在 `pool-d.json` 的 `kv_connector_extra_config` 内加 `"background_pd_receive":false`。两端的 `load_async` 都保持 `false`。这套共享布局按 `use_layerwise` 与 `enforce_eager` 同时为真才走逐层回调。若把普通逐层 Store 例子里的 `layerwise_prefetch_layers=1` 也抄进来，`validate_shared_pool()` 会直接拒绝该配置。这里让每次实验从同样的缓存初态开始，避免前一次写好的对象改变下一次读取范围。[逐层条件与不兼容的字段](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py#L87-L152) · [D 端接收线程默认值](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/connector.py#L67-L73)

`cache_prefix` 是两个引擎共同约定的缓存命名前缀。更换会改变 KV 的权重或布局时要隔离旧对象。`store_tp_size` 决定池按几份逻辑分片组织数据，P 上等于 P 的 TP，这个值必须是 D 本地 TP 的整数倍。Proxy 转发的是交接协议、长度和 ID，数据的对象键由 D 在本地重建。P 发布后 D 各 rank 按对象取回，在所有必需的 KV 和状态完整后才放行。若缺一块，本次接收可能失败。当前实现的软固定尚未向 SDK 真正申请交接期间的保护，做实验要记录淘汰及接收失败。已合入记录、单元测试、适配镜像和带压服务的交付验证分别回答不同问题。[合入记录](https://github.com/vllm-project/vllm-ascend/pull/21000) · [实际交接及接收失败边界](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L73-L104)

<a id="pool-dualpath" data-section></a>
## DualPath 已经能开吗？先看看是谁替谁读了前缀

假设 R2 仍有 128 个旧位置和 1 个新位置，旧 KV 已经写进外部存储。P 机的存储网卡正忙，D 机的存储网卡却空着。DualPath 论文问的是：能不能让 D 代 P 读这 128 个位置，再让 P 照常计算新位置？作者在自己的推理系统里实现并评测了两种读取路径，调度器根据负载为请求选路。两条路最后都让 D 得到完整历史。[论文第 4.1 节与图 4](https://arxiv.org/html/2602.21548v2#S4.SS1) · [调度与评测环境](https://arxiv.org/html/2602.21548v2#S6)

![同一条 R2 分别由 P 读前缀（PE）或由 D 读前缀（DE）。存储先把旧前缀交给哪台机器，决定了 P 完成当前层后要向 D 发哪些位置。图中只数位置，横线长度不表示耗时。](../dist/assets/pool-dualpath-routes.svg)

**由 P 读取前缀（PE）时**，存储把旧前缀放进 P 主机的 DRAM。每算一层，P 把这一层的旧 KV 装入 HBM，利用它算出新位置的 KV，再把本层「旧＋新」交给 D 机的 DRAM。**由 D 读取前缀（DE）时**，同一块旧前缀先进入 D 机的 DRAM。P 在算该层前，经计算网络从 D 取回本层的旧 KV。D 已经握有旧的 128 个位置，P 算完后只须把新位置回送给它。D 待所有层完整，再从自己的 DRAM 装入 HBM，开始生成。论文访问持久存储用包含各层的完整块，D→P 回送则按层。用 D 的存储网卡分担负载，要付出 D 侧 DRAM、计算网络传输和等前缀就绪的代价。[两种块布局与两条数据流](https://arxiv.org/html/2602.21548v2#S4.SS1)

**部署结论（2026 年 12 月 15 日核对）。** 在本章核查的 vLLM-Ascend 开发提交 `c8c0106b` 中，Mooncake 和 MemCache 均有普通池化、逐层存取配置。实验性 `LayerwisePoolConnector` 还可让 P 把本次交接内容发布到 MemCache 并由 D 恢复。在这两种后端的公开配置、调度器与连接器中，未找到实现论文整套「按 PE/DE 存储负载选路、DE 将命中部分反送给这次的 PE」的开关。上游 vLLM 的 Mooncake Store 团队曾把类似的读取方式列为探索方向。查支持时要同时对上引擎、提交和数据方向；有一个 D 端 GET 就宣布部署了论文方案，会少验证最重要的 D→P 一跳。[Ascend Store 角色配置](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#L1718-L1731) · [经 MemCache 交接的源码时序](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/pd_pool/README.md#L143-L195) · [vLLM 与 Mooncake 团队的实现说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-05-06-mooncake-store.md)

同名的上游 PR 讨论的是 Decode 的 token／请求负载均衡，已关闭且未合入；另有上游 CUDA Mooncake 的 RD2H 提案，对应 P GPU→D Host→D GPU，核对时仍在评审。它们的状态都不能外推到 Ascend 已实现的两跳交接。上游 `MultiConnector` 的 `range_aware` 能将相邻的命中区间交给不同子连接器为同一实例加载，这版 Mooncake 的 PD 与 Store 子项都沿用 `supports_load_range=false`，这一组合会回退到单来源加载。[实际范围检测与回退](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L806-L842) · [同名负载均衡 PR](https://github.com/vllm-project/vllm/pull/62696) · [CUDA RD2H 提案](https://github.com/vllm-project/vllm/pull/72612) · [上游范围加载策略](https://github.com/vllm-project/vllm/blob/459c48f0/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L181-L190)

实际排查时，对同一请求和同一个前缀块问三句就能区分它们。第一，旧块是谁从外部池读的？第二，P 在算新后缀**之前**，有没有等 D 送回来的旧块？第三，P 算完后，送到 D 的是完整历史，还是只含此前缺失位置的增量？D 直接查池自用、D 接收 P 的页后再搬到本机卡、D 写回生成的完整块让**下次**请求复用，都可以有 D 侧 I/O。只有把请求、内容范围和方向对上，才能认出论文所说的 DE 读取路径。

<a id="pool-verify" data-section></a>
## 服务起来了，怎样确认字节去了预期的位置？

先确认进程角色，再按 R2 的请求 ID 核对各端记录。给 P0、P1、D 分别记录模型和 tokenizer 版本、KV dtype、块长、各并行度、加载的连接器及其顺序。另记 Store 的租户、容量提供者、池对象放置和当前连接配置。两组部署都能生成同一句 SQL，仍可能一组从池恢复，一组在 P 上重算。

| 观察位置 | R2 应能配对的事件 | 看到异常时先核对什么 |
| --- | --- | --- |
| P1 调度器 | 本地命中位置、池中连续命中位置、仍需加载的位置 | 本地已有前缀会少发 GET。若只有散落的后续块命中，中间的缺口会截断连续前缀。 |
| 容量提供者与 P1 Worker | 相同的键、所在段、每个 rank 的目标地址与长度、GET 完成，随后才有消费本层的 Attention | 查到对象但加载失败，要看对象是否在等待期间被淘汰、注册范围与布局是否匹配。元数据查询本身不会填满目标页。 |
| P 和 D 的 PD Worker | 本次请求的交接标识、发送端点、双方页表或池中对象、接收完成集合 | D2D 看目标显存。D2rH 先找 D 端 Host 就绪，再找同机 H2D 完成。经池交接则查 P 发布、D 各 rank 恢复和尾块。 |
| 设备与网络 | 依实际链路区分同机搬运、跨机存储流量、跨机 PD 流量；逐项对照预计传输的字节数 | 压测响应、批量 API 次数、网口总字节都不能单独说明某一页去了哪。绑定请求与对象时同时保留时间窗、rank、进程及设备。 |

### Trace 里的传输与计算真的重叠了吗？

把播放器切到 R2、每次读取用 3 格，练习标注实际重叠的区间。只在同一条、时钟统一的记录上算。记第 0 层可与预取并行的计算区间为 `[5,7)`，第 1 层实际读入为 `[5,8)`。两段共同覆盖的长度是 `max(0, min(7,8) − max(5,5)) = 2` 格。再假设读取任务仍在 5 入队，复制却因为发送端忙，到 6 才开始，9 才结束。此时共同覆盖只剩 `7−6 = 1` 格。若计算在 7 就需要下一层，留在关键路径上的等待从 1 格变成 2 格。拿入队时间当复制开始时间，这一格差别就消失了。

在实际设备上，可以按下表记录同一条请求的各个时间点。表中的函数用来定位代码，各后端的默认日志未必包含全部时间。只有 CPU 侧的调用起止时，能量出调用占用的区间。要计算设备拷贝与计算实际重叠多少，还需要能识别对应工作的设备或传输引擎事件。

| 想解释的空档 | 沿着哪个调用找 | 还要配对哪条记录 |
| --- | --- | --- |
| 非逐层读之前为什么空着 | P 的 `_wait_for_block_zeroing_before_get` 进入、退出，再记 `m_store.get` 进入、返回 | 同一计算流此前的任务、接收地址与返回码。把 GET 之前的同步单独计时。 |
| 第 1 层提前排了队，为什么仍等 | 第 0 层记录 `AttentionLoadGate`，接收线程等到该事件完成，开始读取，到 `layer_load_finished_events[1]` 置位 | 第 1 层的等待入口与退出、设备实际传输、首个消费旧 KV 的算子。若进入等待时已经完成，读取再长也不等于这一层阻塞了同样久。 |
| 当前请求没等池中写入完成，下一批却慢了 | 发送入队、源页事件满足、写入结束、发布成功，接着查下一轮 `wait_for_previous_save` | 上一批仍未完成的保存任务。普通逐层入口也会等上一轮，具体追到 `_wait_for_final_layer_save` 排空发送队列。[逐层准备](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L676-L684) · [上一轮保护](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1565-L1572) · [等待末层](https://github.com/vllm-project/vllm-ascend/blob/c8c0106b/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1895-L1903) |
| D 看上去读完了，为什么还没算 | 直连对齐 READ 成功和接收通知。经池对齐每一片 `Pool PD GET` 的对象数、字节和状态 | 最慢分片何时成功、调度器何时收到完成集合、何时真正选中该请求。若全部完成后还在排队，后半段要查调度。 |

实测先固定一种后端、同一类 PD 交接，分别测量 R1 未命中时的写入和 R2 命中后的读取。对照组用整块同步读，实验组改为逐层并记录关联的预取配置。比较后端时另开一组，固定读写模式和放置位置。每次重新准备缓存初态，先核对两组的命中长度、输出与读写字节，再比较耗时。若切换配置连对象格式也变了，要分别建池或隔离命名空间，避免把一组的冷启动和另一组的热命中放在一起比较。

如果目标是评价速度，保持模型、硬件、请求到达、P/D 路由和初始缓存一致。先在关闭 profiler 时重复跑相同负载，分别报告首次写入和已热前缀的 TTFT、后续 ITL、吞吐及失败数。再取两端同轮的设备 Trace、池侧事件与网口计数，区分 P 等 GET、D 等第一跳及等 H2D。两机时钟未校准时，各用自己的相对时间轴，按请求与完成信号连依赖。本章新增配置和字节播放器依据公开源码与可复算输入，尚未取得对应拓扑的同条件跨机 Trace 或服务性能结果。[同条件采样与服务指标对照](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/README.md#特性前后对照的固定流程)

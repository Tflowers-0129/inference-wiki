# 从一行 logits 到用户看到的字

模型给请求 R 选中了一个能解码成 `OK` 的 Token。客户端收到的第一条消息里却没有字。下一条只出现 `O`，最后一条才补上 `K`。模型改了答案吗？要复原这三步，得同时看采样器选中的 **Token ID**、解码器拼出的**文本**，以及服务已经发给客户端的**文本增量**。

沿上游 GPU ModelRunnerV2 的普通文本生成，固定单卡、单请求、无投机。请求走 `/v1/completions`，只生成一个回答，开启流式返回，关闭 echo 和 logprobs，流式间隔为 1。把三次模型输出设成可手算的数据，ID 用 GPT-2 的实际词表。本例要求一遇到 `END` 就停止生成，这段文字叫作**停止字符串**（简称停止串）。解码器要暂存一部分字符，才能判断它们是否属于 `END`。文中的 ID、逐步解码和暂存过程已在 CPU 用词表及所引解码逻辑复核。服务通过服务器发送事件（SSE）把回答逐段发给客户端。本文按源码推演每轮单独发出一条消息的情形。如果 API 服务来不及读取，输出收集器也可以合并几轮新增的文字。[Runner 的采样入口](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1599-L1648) · [GPT-2 词表](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json) · [流式增量的合并条件](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L49-L78)

先认清谁拿着什么。**模型**先给词表里的候选打分，这些还没转换成概率的分数叫作 **logits**。**采样器**从中选一个编号，**解码器**把到手的编号拼成能发出的字。最后把字送到客户端的是 API 服务。沿这版服务追请求 R，前两行发生在模型执行和引擎侧，后两行发生在接收引擎消息的 API 侧。

```text
GPUModelRunner.sample_tokens → sample → compute_logits → Sampler：分数变成 sampled_token_ids
Scheduler.update_from_output：按请求装成 EngineCoreOutput(request_id, new_token_ids, finish_reason)
    ── EngineCore 跨进程交付；AsyncLLM 的后台任务 await get_output_async() ──
OutputProcessor.process_outputs：按请求更新解码器，向该请求的队列交付 RequestOutput
OpenAIServingCompletion.completion_stream_generator：取文本增量，写出 SSE data 事件
```

中间的横线标出异步消息边界。一次模型调用可以给出 11380，API 一侧收到该 ID 时，还得检查停止串缓冲里有几个字符可以放行。因此调试第一条空消息时，可以先看消息里的 `new_token_ids`，再看对外发送的 `text`。[Runner 调用采样器](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L2124-L2144) · [按请求组装引擎消息](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/scheduler.py#L2261-L2275) · [API 后台任务收取并处理输出](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/async_llm.py#L845-L871) · [服务生成 SSE](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/entrypoints/openai/completion/serving.py#L419-L443)

## 词表那么大，这一轮该读哪一行？

R 的提示词刚好处理完。在这条单卡路径上，Runner 用 `input_batch.logits_indices` 取末层隐藏状态中要预测的行，然后用 `model.compute_logits` 做词表投影。R 在批次中占哪一行，决定取谁的上下文。输出分数矩阵的每一列则对应词表里的一个候选 Token。一行可以有成千上万个分数，这次普通采样只从中选出一个 ID。[选行、投影与采样](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1607-L1648) · [第二章的三行 logits 与有效输出](从一轮调度到一次前向.md)

假设提示词只有 5 个位置，编号 0～4，恰好在一轮里全部算完，末层交来 5 行向量。R 接下来要的是**读完位置 4 之后**的第一个新 ID。因此本例取 `logits_indices=[4]`，从 5 行中拿最后一行给词表投影（LM Head）。若向量有 H 个数、词表有 V 项，选行前是 `[5,H]`，选行后是 `[1,H]`，投影后是 `[1,V]`。下标 4 指上下文算到了哪里，后面的 11380 指这个上下文下哪一列候选被选中。[Runner 的普通选行分支](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1613-L1643) · [词表投影的输入与权重](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/model_executor/layers/logits_processor.py#L136-L178)

为了方便手算，只给三个候选保留原分数，其余候选的分数都设为负无穷。三个可选 ID 是 11380（`OK`）、15285（`NO`）和 30（`?`），本行分数依次取自然对数 `[ln 6, ln 3, ln 1]`。没有重复惩罚、语法限制或其他分数修正。同一行交给两条使用不同采样参数的请求，结果可以不同；V2 通过 `expanded_idx_mapping` 把每一行对应到该请求的参数，并取这一行在请求中的位置。[逐请求采样状态与行映射](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L93-L109) · [取位置与映射](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L134-L163)

这三个分数可以由一次很小的矩阵乘产生。把位置 4 的隐藏向量缩小成 `[1,2]`，给 `OK`、`NO`、`?` 三个候选各放一行权重，依次是 `[ln 2, (ln 3)/2]`、`[ln 3,0]`、`[0,0]`，没有偏置。第一个点积是 `1×ln 2+2×(ln 3)/2=ln 6`，后两个是 `ln 3` 和 0。这里用自然对数来造容易手算的分数；实际模型从权重文件读系数。分数 0 仍有机会被选中，因为它取指数后是 1。把一个候选过滤为负无穷，取指数后才是 0。

## 温度、top-k 和 top-p 各改了什么？

设 R 的温度 `T=1`。把每个分数取指数，得到 [6,3,1]；除以总和 10，就是概率 [0.6,0.3,0.1]。这一步叫 softmax。若改成 `T=0.5`，先把每个分数除以 0.5，再取指数，权重就成了 [36,9,1]。最大分数仍属于 `OK`，它的概率却从 0.6 增到 `36/46≈0.783`。温度为 0 时，Runner 走贪心选择，取分数最高的 `OK`，不用做除以零的运算。[温度与贪心设置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/sampling_params.py#L609-L619) · [温度内核](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/gumbel.py#L22-L45)

回到温度 1。**top-k** 按候选个数筛，`k=2` 时只留下得分最高的 `OK` 和 `NO`。**top-p** 按累计概率筛，从最大概率向下取，到第一次达到阈值为止。只开 `top_p=0.75` 时，第一项 0.6 不够，加上第二项到 0.9，留下两项。重新归一化后，真正参与抽样的概率为 `[0.6/0.9, 0.3/0.9, 0]=[2/3,1/3,0]`。下表固定这一行，逐次改变一个条件。本例没有同分候选。[top-k 掩码、top-p 累计概率与过滤顺序](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/sample/ops/topk_topp_sampler.py#L473-L514)

| 条件 | top-p 看到的概率 | 最终抽样概率，按 OK、NO、? 排列 |
| --- | --- | --- |
| T=1，只开 p=0.75 | [0.6, 0.3, 0.1] | [2/3, 1/3, 0] |
| T=0.5，仍只开 p=0.75 | [36/46, 9/46, 1/46] | [1, 0, 0] |
| T=1，同时开 k=2、p=0.65 | top-k 先留两项，成为 [2/3, 1/3, 0] | [1, 0, 0] |

最后一行的先后次序会改变答案。如果跳过 top-k，0.6 小于 0.65，top-p 会再收进 `NO`。先做 top-k 后，`OK` 的概率已经是 2/3，超过 0.65，单它一个就够了。

<a id="sampling-draw"></a>

### 已经有概率，这一轮到底选哪个 ID？

固定这行分数，先用一个随机数手算采样结果。按 `SamplingParams` 的默认温度和筛选参数（`T=1, top_k=0, top_p=1`），三个候选的概率是 [0.6,0.3,0.1]。把从 0 到 1 的区间（含 0、不含 1，写作 `[0,1)`）按概率大小依次划给 `OK`、`NO`、`?`，分界点是 0.6 和 0.9。现在 R 把 `top_p` 改成 0.75，留下的两个区间变成 [0,2/3) 和 [2/3,1)。假设从 `[0,1)` 均匀抽到的随机数是 0.63。按第一组区间会选 `NO`，按第二组会选 `OK`。无论用哪组，一个随机数最终只选一个 ID。[采样参数的默认值](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/sampling_params.py#L302-L319)

也可以把它画成 100 张等可能的签。原来有 60 张写着 OK、30 张写着 NO、10 张写着问号。过滤掉最后 10 张，还剩 90 张，OK 仍有 60 张，所以抽到它的机会变成了 `60÷90=2/3`。这里的 0.75 只决定在哪一个候选处停下。保留的完整候选一共占原概率的 0.9，随后用这个 0.9 当分母。

回到实际的 GPU ModelRunnerV2。给 R 显式设 `seed=2`，使用 FP32 的 Gumbel 分支。假设提示词占位置 0～4，取位置 4 的 logits 预测位置 5。Runner 查到这行所属请求，先按 R 的参数筛选，再给**每个候选 ID** 生成自己的伪随机数 `U`。内核把它变成扰动 `g = −ln(−ln(1−U))`，最后选“筛选后的分数 + g”最大的 ID。下面给出这次的 U 和用自然对数复算的近似值。纸上的 0.63 解释概率区间，表里的三个 U 对应 GPU 的取样方法。[种子与融合采样的分支条件](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L301-L355) · [按种子、位置和 ID 生成 U](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/gumbel.py#L97-L125) · [FP32 扰动与最大值](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/gumbel.py#L182-L205)

| 候选 ID | U（约） | 扰动 g（约） | 全保留时，原分数 + g | R 开启 top_p=0.75 后 |
| --- | --- | --- | --- | --- |
| 11380（OK） | 0.511319 | 0.334 | ln 6 + 0.334 ≈ 2.126 | **2.126，选中** |
| 15285（NO） | 0.913170 | −0.894 | ln 3 − 0.894 ≈ 0.205 | 0.205 |
| 30（?） | 0.048980 | 2.991 | **ln 1 + 2.991 ≈ 2.991，选中** | 过滤后为负无穷 |

这次 `?` 的原始概率只有 0.1，扰动却足以让它赢过另外两项。R 设置了 top-p，`?` 已在抽签前出局，因此这一轮送去解码的是 11380。若改成 `T=0`，内核跳过随机扰动，直接按原来的最高分 `ln 6` 选 `OK`。两种方式这次给出同一个 ID，再抽时的规则却不同。

<!-- SAMPLING_DRAW -->

<!-- DETAILS: 在 CPU 上从 seed 和三个 ID 重算这次抽签 -->

安装 Python 包 `mmh3`。在本例的小正整数范围内，把种子低 32 位、高 32 位、输入位置和词表 ID 写成四个小端整数，就能复算固定版本使用的 MurmurHash3。以下用标准数学函数计算扰动。结果核对到表中的精度，GPU 内核另有 FP32 的对数近似。

```python
import math
import struct
import mmh3

def draw(seed, pos, weights):
    scores = {}
    for token_id, weight in weights.items():
        key = struct.pack("<IIII", seed, 0, pos, token_id)
        bits = mmh3.hash(key, signed=False)
        u = (bits + 0.5) / 2**32
        scores[token_id] = math.log(weight) - math.log(-math.log1p(-u))
    return max(scores, key=scores.get)

print(draw(2, 4, {11380: 6, 15285: 3, 30: 1}))  # 30
print(draw(2, 4, {11380: 6, 15285: 3}))         # 11380
print(draw(6, 4, {11380: 6, 15285: 3}))         # 15285
print(sum(draw(seed, 4, {11380: 6, 15285: 3}) == 11380 for seed in range(600)))  # 394
```

<!-- /DETAILS -->

<!-- DETAILS: 想看概率证明时，再把三个候选想成三只钟 -->

为什么比较加了噪声的分数，抽中 `OK` 的机会恰好是 2/3？可以把同一运算改写成比较两只钟。设权重为 w，给每个候选独立抽取一个均匀随机数 U，令它在 `t = −ln(1−U)/w` 时响。刚才比较的分数正是 `−ln(t)`，分数最大就等于响得最早。这只钟到 t 还没响的概率是 `exp(−w·t)`。用权重 6 和 3 同时开两只钟，`OK` 先响的概率为 `∫₀^∞ 6·exp(−6t)·exp(−3t) dt = 6/(6+3) = 2/3`。放回权重为 1 的第三只钟，分母就回到 10。这是对独立均匀随机数的概率推导。[Gumbel-max 的分类采样公式](https://arxiv.org/abs/1611.01144)

<!-- /DETAILS -->

实际记录怎么验证这个 2/3？固定同一个前缀、同一行 logits 和同一套筛选参数，每次重新抽样，统计这个预测位置上 `OK` 的次数除以抽样次数。独立抽 600 次，期望得到 400 个 `OK`。上面的 CPU 代码遍历种子 0～599，实际得到 394 个 `OK`、206 个 `NO`。如果每次都用同一显式 seed、位置、候选 ID 和相同分数，在这里会复用同一套扰动。批次中 R 从第几行取到自己的 seed 由 `expanded_idx_mapping` 决定。下一次前向，输入位置从 4 变成 5，用来生成随机扰动的参数也随之改变，模型还会读入刚选出的 `OK`，算出新的一行分数。把整段回答中所有位置的 `OK` 加起来，测到的是另一组上下文混合后的频率。重放整段输出时还须固定模型计算和采样后端。[请求种子的写入](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/states.py#L41-L58) · [取本行的输入位置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L134-L159) · [内核取请求种子和位置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/gumbel.py#L231-L269)

投机解码要保持的就是**给定同一前缀，普通采样选中每个候选 Token 的概率**。另看投机篇预测位置 11 的那一行，前缀已确认到位置 10 的 d2，候选换成 [d3,x,y]。假设原始分数为 [ln 3,ln 2,ln 1]，温度为 1，保留全部候选，普通抽样就会按 `p=[1/2,1/3,1/6]` 选下一项。投机解码的拒绝采样先让 Draft 按自己的 q 提议，再根据 p 和 q 决定接受或校正。检验它要看最终各 ID 的概率能否回到 p；即使分布相同，两次单独抽签也可能得到不同的 ID。[沿位置 11 手算接受与校正](../dist/speculation.html#spec-rejection)

**试一试。** 如果日志显示 `OK` 的 logprob（概率的自然对数）约为 −0.511，是否与实际抽中它的概率 2/3 矛盾？

<!-- DETAILS: 先查日志对应哪一组分数 -->

`ln(0.6)≈−0.511` 来自原始 logits，而 `ln(2/3)≈−0.405` 来自过滤后重新归一化的分布。V2 按配置决定用原始还是处理后的分数计算 logprobs。查日志先确认模式和请求参数。二者都记录概率信息，但回答的是采样流程中不同位置的问题。[计算 logprobs 时选择 logits](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L171-L186)

<!-- /DETAILS -->

## ID 已选中，为什么第一个字还没发出来？

这一轮选出了 ID 11380。它能作为下一轮的模型输入。与此同时，输出处理器把这个 ID 交给和模型配套的分词器做反向转换，即**解码**。在 GPT-2 词表里，11380 本身就表示两个字符 `OK`。反过来也有多个 ID 才能拼出一个字符的情况。比如把 UTF-8 的三个字节 E7、8C、AB 分别放进 GPT-2 的单字节 Token，ID 为 [163,234,104]，连起来是“猫”。前一两个字节都还不是完整字符。快速解码器保留一个 `DecodeStream`，逐个喂入 ID，按它返回的文本增加输出。[GPT-2 的字节级词表与解码器](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json) · [V2 输出端的流式解码](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L179-L238)

<!-- DETAILS: 在 CPU 上核对同一个字何时拼齐 -->

把上面链接的 GPT-2 `tokenizer.json` 下载到当前目录，只需安装 Hugging Face 的 `tokenizers` 库即可运行。下面直接给出 ID，跳过模型前向，也不设置停止串。一个 `DecodeStream` 保存一条序列的解码进度。

```python
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

tokenizer = Tokenizer.from_file("tokenizer.json")
for ids in ([11380, 36, 8575], [163, 234, 104]):
    stream = DecodeStream(skip_special_tokens=True)
    print([stream.step(tokenizer, token_id) for token_id in ids])
```

第一组依次得到 `['OK', 'E', 'ND']`；第二组得到 `[None, None, '猫']`。前两次没有可输出的完整字符，第三个 ID 进来才拼齐。这个例子核对的是指定 ID 序列的反向解码。把“猫”交给分词器编码时，词表如果有合并过的片段，就可能用更少的 ID。

<!-- /DETAILS -->

现在为 R 指定文本停止串 `stop=["END"]`，取 `min_tokens=0`、`include_stop_str_in_output=false`，且暂时不触发 EOS 和长度上限。紧接着的两轮，假设模型依次选到 36（`E`）和 8575（`ND`）。这些是新前向在不同上下文上的结果。第二轮会读第一轮留下的 `OK`，第三轮会读第二轮留下的 `E`。解码端把三个 ID 依次拼成 `OKEND`。它要做到两件事：发现 `END` 就结束，并保证已经发给用户的内容里没有这个停止串。

在所查实现中，只要配置了要从输出中排除的停止串，解码时先暂存末尾的 `最长停止串字符数 − 1` 个字符。本例是 `3−1=2`。因此连最初不属于停止串的 `OK` 也暂时留在缓冲里。输出端每轮只交出**超过保留长度且上次还没发过**的那段文字。结束时解除保留，按匹配位置截掉停止串。[字符保留长度](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L75-L94) · [查找跨轮停止串并提取增量](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L132-L176)

![请求依次采到 OK、E、ND。停止串 END 跨两轮才拼齐，第一轮没有可发字符，第二轮发 O，第三轮截断并发 K。](../dist/assets/sampling-stop-output.svg)

第二轮累计文本是 `OKE`，保留最后两字符 `KE` 后，最前面的 `O` 才首次可以发出。第三轮识别出从字符偏移 2 开始的 `END`，完整可见文本变为 `OK`。上次已经发过 `O`，所以本次只发 `K`。若去掉文本停止串，缓冲长度会变成零，第一轮即可把整个 `OK` 发出去。要对照这两个条件，只看第一个模型前向的耗时还不够。

### 模型算到了哪个位置，客户端又收到了几个字符？

把前向、KV 和文本放在同一张表里。以下仍取提示词占位置 0～4、普通单步生成的三轮，只记每次前向已经写好的有效 KV，省去下一轮预留和停止后回收。

| 本轮真正送入模型的内容 | 前向后已写 KV 的位置 | 本轮采到的下一位置与 ID | 这一步结束时用户能看到的全文 | 此前已发字符数 → 本轮发出 |
| --- | --- | --- | --- | --- |
| 5 个提示词位置 | 0～4 | 位置 5，11380（OK） | 空，保留 OK | 0 → 空 |
| 位置 5 的 OK | 0～5 | 位置 6，36（E） | O，保留 KE | 0 → O |
| 位置 6 的 E | 0～6 | 位置 7，8575（ND） | 截去 END，留下 OK | 1 → K |

第二轮的模型之所以能读到完整的 OK，是因为模型使用上次采到的 **ID**，不必等客户端看见字符。第三轮结束时，这三次前向已经选出 3 个输出 ID，只有前两个作为新输入参加了后续前向。表中第三次前向还没有替 ND 写 KV。即使执行器提前准备下一轮，文本端因为命中停止串而决定给用户的可见全文仍是 OK。

源码里的 `_last_output_text_offset` 保存上一次已经交出的字符数。第二轮的文本长度为 3，保留 2 个，可以发出前 `3−2=1` 个字符，取 `"OKE"[0:1]` 得 O。第三轮先把停止串截掉，变成长度 2 的 OK；请求结束后保留长度归零，取 `"OK"[1:2]` 才得到 K。若每轮把全部可见文本都追加到界面，第二轮追加 O、第三轮又追加 OK，最终会错误地显示 OOK。[截断文本与保留 ID 的位置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L132-L155) · [按偏移取文本增量](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L161-L176)

## EOS、文本停止串和最大输出长度分别由谁处理？

把第三轮改成三种不同的结果。假设前两轮仍然已经生成 `OK` 和 `E`，客户端已经看到了 `O`。保持 `stop=["END"]`，开启默认的 EOS 停止，不显示特殊 Token。下面只保留每个分支的一个触发条件。

| 第三轮采到什么 | 谁发现可以结束 | 当轮交给客户端的文字 | 最终可见全文 |
| --- | --- | --- | --- |
| 8575，即 ND，尚未达到长度上限 | 输出处理器解码后匹配 END，记录停止串 | K | OK |
| 50256，即 GPT-2 的 EOS，尚未达到长度上限 | Scheduler 按结束 ID 停止；未拼成 END 的文本在结束时放行 | KE | OKE |
| 30，即 ?，并且这次设定 max_tokens=3 | Scheduler 发现已经有 3 个输出 ID，达到长度上限 | KE? | OKE? |

EOS 是词表里一个特殊 ID，GPT-2 使用 `<|endoftext|>`。服务不需要看到文本里出现字面上的“EOS”才停止。对照第一行，三个普通 ID 就能在文本端拼出一个停止串。匹配成功时，输出处理器设置 `finish_reason=stop` 并记录 `stop_reason="END"`；如果 EngineCore 仍把请求当作活跃请求，输出端会请求终止它。长度上限的路径则返回 `finish_reason=length`。这两个停止位置也解释了为什么最终文本只有两个字符，模型却已经生成了三个 ID。[Scheduler 检查 EOS、停止 ID 和长度](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/utils.py#L99-L119) · [输出端处理文本匹配](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L765-L795) · [结束时通知引擎](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L799-L824)

<!-- SAMPLING_STREAM -->

先在「隐去 END」中前进到第二轮发送。屏幕上只有 O，解码器里已有 OKE，KV 则写到了位置 5。现在只改 `include_stop_str_in_output=true`，选「保留 END」再走两轮。解码器仍要检查停止串，既然允许显示匹配内容，便无需暂存最后两个字符。第一轮发 OK，第二轮发 E，第三轮发 ND，同时报告 `stop`。两次都采到了相同的三个 ID，用户第一次看到文字的轮次却不同。[何时将缓冲长度置零](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L83-L94) · [保留停止串时怎样决定截断位置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L342-L370)

### 第三个 ID 同时达到长度上限并拼出停止串，哪个原因会发给客户端？

仍让第三轮选 ND，改回隐去 END，再把 `max_tokens` 调成 3。在播放器里选「同时达到上限 3」，先停在第三轮采样。Scheduler 看到第三个输出 ID 是 8575，既非 EOS，也不在用户指定的停止 Token ID 列表中。此时输出数已经到 3，所以引擎消息带着 `length`。接下来同一个 ID 还会经过文本检查。

```text
EngineCoreOutput          new_token_ids=[8575]，finish_reason=length
OutputProcessor           detokenizer.update([8575], stop_terminated=False)
解码器                     OKE + ND → OKEND → 匹配 END，截到 OK
OutputProcessor           finish_reason=stop，stop_reason="END"
发给客户端的 choices[0]          text="K"，finish_reason="stop"
```

为什么第二行传的是 False？这个参数问的是「引擎是否因停止 ID 结束」。达到长度上限时，最后一个普通 ID 仍要解码。输出处理器拿到匹配的停止串后会改写原因。这里引擎已经结束，不必再请求它中止。若尚未达到长度上限，检测到相同的 END 时引擎可能仍在运行，才会把请求 ID 放进待中止列表。这两条路径的屏幕文字和最后一条 `choices[0]` 的内容相同，查日志时要同时看引擎消息和输出处理器的结果。[按 ID 和长度判断](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/utils.py#L99-L119) · [解码时怎样处理最后一个 ID](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L96-L155) · [改写原因和按需中止](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L765-L820)

## SSE 里的第一条消息和第一个可见字符各在哪一轮？

回到原来的 `OK`、`E`、`ND` 路径。服务端把每轮补全结果放进响应里的数组 `choices`。本例只生成一个回答，所以每次新增的文字写进第一项 `choices[0].text`，序列化为 SSE 的 `data:` 事件。这里选文本补全接口。聊天接口组织消息的字段另见[投机篇的客户端采集口径](投机解码与流式指标.md)。只列本例要观察的三个字段，假设每轮独立送到客户端，并开启 `stream_options.include_usage`。

| 客户端读到的事件 | text | finish_reason | 这时候看得到什么 |
| --- | --- | --- | --- |
| 第一轮的 `choices[0]` | 空字符串 | null | 模型已给出 ID，页面还没有内容 |
| 第二轮的 `choices[0]` | O | null | 第一个可见字符出现 |
| 第三轮的 `choices[0]` | K | stop | 拼上这一段后得到 OK |
| usage 事件 | 无 `choices[0]` | 无 `choices[0]` | completion_tokens 为 3 |
| [DONE] | 无 `choices[0]` | 无 `choices[0]` | 本次 SSE 流结束 |

为什么第一轮能有空文本事件？这个接口只有在文本和 token ID 列表都为空、且满足其他条件时，才会跳过开头的空消息。第一轮已有 11380，服务可以发出一条消息，其中 `choices[0].text` 是空字符串。它按输出 ID 的个数累计 `completion_tokens`；`ND` 补全了停止串，也占本例中的一个生成位置。最后的 `[DONE]` 是服务端写出的流结束标记，在模型的三个 ID 之外。[流式响应的过滤和计数](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/entrypoints/openai/completion/serving.py#L360-L443) · [附加 usage 和结束标记](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/entrypoints/openai/completion/serving.py#L445-L503)

如果测量对象是用户等待首个可见文本的时间，起点取客户端发送请求，终点取客户端读到第一个非空文本增量。本例终点是收到 `O`。另一个探针可以记录采样器选中 11380 的时刻，还有一个探针可以记录收到第一个完整 SSE 事件的时刻。把这些时刻按同一请求配对，才能分辨等待来自模型执行、停止串缓冲，还是 API 与客户端之间的传输。本例只确定先后；耗时须用实际服务和客户端分别记录。事件还可能在传输中被拆开或合并，计数应以解析完毕的事件和字段为准。[项目中的真实 HTTP/SSE 缓冲实验](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/sse-buffering.py)

<a id="a5-stop"></a>
### 停止串一次也没匹配，怎么还会晚出字？

换到 Qwen3-8B 的 A5 双卡服务，仍用 `/v1/completions`，不经过代理，不开投机。每次输入 257 个 Token，命中 256 个，固定生成 4 个。先不设停止串，再只加一个不会出现在答案里的 `#never-matches-this-output#`，并要求隐藏停止串。两次返回的 ID 都是 `[362,425,362,425]`。下面是第一对实测，时间从各自发出请求算起。引号里的前导空格也属于文本。

| 第几条带 ID 的消息 | 新 ID | 不设停止串，收到时间与增量 | 隐藏长停止串，收到时间与增量 |
| --- | ---: | --- | --- |
| 1 | 362 | 35.948 ms，`" A"` | 35.141 ms，`""` |
| 2 | 425 | 68.249 ms，`" B"` | 67.066 ms，`""` |
| 3 | 362 | 100.357 ms，`" A"` | 98.649 ms，`""` |
| 4 | 425 | 132.513 ms，`" B"` | 130.224 ms，`" A B A B"` |

拿前面的规则来算。停止串长 27 个字符，可能需要保留末尾 26 个。答案总共只有 8 个字符，前三条消息都有新 ID，暂时没有可交付的文字。第 4 条以 `length` 结束，整段文字才放出来。最后一条消息里的新 ID 仍只有 425，`completion_tokens` 一共为 4。

交换顺序测了 8 对，长停止串这一侧每次都出现前三条空文本。首个 ID 的到达时间中位数是 34.969 ms，首个非空文本是 129.814 ms。这里只记录了客户端读到各条消息的时间，没测到服务内部每一步分别用了多久。[8 对原始消息](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/a5-prefix-projection/buffer.jsonl) · [客户端与复算方法](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/a5-prefix-projection/README.md#stop)

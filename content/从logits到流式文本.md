# 从一行 logits 到用户看到的字

模型给请求 R 选中了一个能解码成 `OK` 的 Token。客户端收到的第一条消息里却没有字。下一条只出现 `O`，最后一条才补上 `K`。模型改了答案吗？要复原这三步，得同时看采样器选中的 **Token ID**、解码器攒下的**文本**，以及服务已经发给客户端的**文本增量**。

沿上游 GPU ModelRunnerV2 的普通文本生成，固定单卡、单请求、无投机。请求走 `/v1/completions`，取一个补全，开启流式返回，关闭 echo 和 logprobs，流式间隔为 1。把三次模型输出设成可手算的数据，ID 用 GPT-2 的实际词表。文中的 ID、逐步解码和停止串缓冲已在 CPU 用词表及所引解码逻辑复核。SSE 按源码推演各轮单独送出的情形，消费者来不及取时，输出收集器也可以合并增量。[Runner 的采样入口](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1599-L1648) · [GPT-2 词表](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json) · [流式增量的合并条件](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L49-L78)

## 词表那么大，这一轮该读哪一行？

R 的提示词刚好处理完。在这条单卡路径上，Runner 用 `input_batch.logits_indices` 取末层隐藏状态中要预测的行，然后用 `model.compute_logits` 做词表投影。R 在批次中占哪一行，决定取谁的上下文。词表的每一列则对应一个可能的下一 Token。一行可以有成千上万个分数，这次普通采样只从中选出一个 ID。[选行、投影与采样](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/model_runner.py#L1607-L1648) · [第二章的三行 logits 与有效输出](从一轮调度到一次前向.md)

先让整张词表只有三个候选有有限分数，其余都视作负无穷。三个可选 ID 是 11380（`OK`）、15285（`NO`）和 30（`?`），本行分数依次取自然对数 `[ln 6, ln 3, ln 1]`。没有重复惩罚、语法限制或其他分数修正。同一行交给两条使用不同采样参数的请求，结果可以不同；V2 通过 `expanded_idx_mapping` 把每一行对应到该请求的参数，并取这一行在请求中的位置。[逐请求采样状态与行映射](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L93-L109) · [取位置与映射](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L134-L163)

## 温度、top-k 和 top-p 各改了什么？

设 R 的温度 `T=1`。把每个分数取指数，得到 [6,3,1]；除以总和 10，就是概率 [0.6,0.3,0.1]。这一步叫 softmax。若改成 `T=0.5`，先把每个分数除以 0.5，再取指数，权重就成了 [36,9,1]。最大分数仍属于 `OK`，它的概率却从 0.6 增到 `36/46≈0.783`。温度为 0 时，Runner 走贪心选择，取分数最高的 `OK`，不用做除以零的运算。[温度与贪心设置](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/sampling_params.py#L609-L619) · [温度内核](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/gumbel.py#L22-L45)

回到温度 1。**top-k** 按候选个数筛，`k=2` 时只留下得分最高的 `OK` 和 `NO`。**top-p** 按累计概率筛，从最大概率向下取，到第一次达到阈值为止。只开 `top_p=0.75` 时，第一项 0.6 不够，加上第二项到 0.9，留下两项。重新归一化后，真正参与抽样的概率为 `[0.6/0.9, 0.3/0.9, 0]=[2/3,1/3,0]`。下表固定这一行，逐次改变一个条件。本例没有同分候选。[top-k 掩码、top-p 累计概率与过滤顺序](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/sample/ops/topk_topp_sampler.py#L473-L514)

| 条件 | top-p 看到的概率 | 最终抽样概率，按 OK、NO、? 排列 |
| --- | --- | --- |
| T=1，只开 p=0.75 | [0.6, 0.3, 0.1] | [2/3, 1/3, 0] |
| T=0.5，仍只开 p=0.75 | [36/46, 9/46, 1/46] | [1, 0, 0] |
| T=1，同时开 k=2、p=0.65 | top-k 先留两项，成为 [2/3, 1/3, 0] | [1, 0, 0] |

最后一行的先后次序会改变答案。如果跳过 top-k，0.6 小于 0.65，top-p 会再收进 `NO`。先做 top-k 后，`OK` 的概率已经是 2/3，超过 0.65，单它一个就够了。

### 已经有概率，为什么每次不一定选同一个词？

继续用第一行的 [2/3,1/3,0]。手算时可以把 [0,1) 划成两段，均匀抽到 0.40 就落在 `OK` 的区间，抽到 0.90 则落在 `NO` 的区间。本次教学轨迹沿 `OK` 走。0.40 只是演示按概率取样的一种办法。

固定到这里的 GPU 代码，显式设置请求级 `seed` 后，普通采样进入先做 top-k/top-p 过滤、再用 `gumbel_sample` 选 ID 的分支。内核用请求的种子、位置和候选索引构造随机扰动，加到保留候选的分数上，再取最大值。实际内核不会去查手算中那条 0.40 的分界线；换后端或采样实现也要重新核对种子的行为。[融合采样的选择与 Gumbel 路径](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/sampler.py#L288-L356) · [按位置生成扰动并选取 ID](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/worker/gpu/sample/gumbel.py#L165-L208)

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

在所查实现中，只要配置了要从输出中排除的停止串，运行中先扣住末尾的 `最长停止串字符数 − 1` 个字符。本例是 `3−1=2`。因此连最初不属于停止串的 `OK` 也暂时留在缓冲里。输出端每轮只交出**超过保留长度且上次还没发过**的那段文字。结束时解除保留，按匹配位置截掉停止串。[字符保留长度](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L75-L94) · [查找跨轮停止串并提取增量](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/detokenizer.py#L132-L176)

![请求依次采到 OK、E、ND。停止串 END 跨两轮才拼齐，第一轮没有可发字符，第二轮发 O，第三轮截断并发 K。](../dist/assets/sampling-stop-output.svg)

第二轮累计文本是 `OKE`，保留最后两字符 `KE` 后，最前面的 `O` 才首次可以发出。第三轮识别出从字符偏移 2 开始的 `END`，完整可见文本变为 `OK`。上次已经发过 `O`，所以本次只发 `K`。若去掉文本停止串，缓冲长度会变成零，第一轮即可把整个 `OK` 发出去。要对照这两个条件，只看第一个模型前向的耗时还不够。

## EOS、文本停止串和最大输出长度分别由谁处理？

把第三轮改成三种不同的结果。假设前两轮仍然已经生成 `OK` 和 `E`，客户端已经看到了 `O`。保持 `stop=["END"]`，开启默认的 EOS 停止，不显示特殊 Token。下面只保留每个分支的一个触发条件。

| 第三轮采到什么 | 谁发现可以结束 | 当轮交给客户端的文字 | 最终可见全文 |
| --- | --- | --- | --- |
| 8575，即 ND，长度上限还早 | 输出处理器解码后匹配 END，记录停止串 | K | OK |
| 50256，即 GPT-2 的 EOS，长度上限还早 | Scheduler 按结束 ID 停止；未拼成 END 的文本在结束时放行 | KE | OKE |
| 30，即 ?，并且这次设定 max_tokens=3 | Scheduler 发现已经有 3 个输出 ID，达到长度上限 | KE? | OKE? |

EOS 是词表里一个特殊 ID，GPT-2 使用 `<|endoftext|>`。服务不需要看到文本里出现字面上的“EOS”才停止。对照第一行，三个普通 ID 就能在文本端拼出一个停止串。匹配成功时，输出处理器设置 `finish_reason=stop` 并记录 `stop_reason="END"`；如果 EngineCore 仍把请求当作活跃请求，输出端会请求终止它。长度上限的路径则返回 `finish_reason=length`。这两个停止位置也解释了为什么最终文本只有两个字符，模型却已经生成了三个 ID。[Scheduler 检查 EOS、停止 ID 和长度](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/core/sched/utils.py#L99-L119) · [输出端处理文本匹配](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L765-L795) · [结束时通知引擎](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/v1/engine/output_processor.py#L799-L824)

## SSE 里的第一条消息和第一个可见字符各在哪一轮？

回到原来的 `OK`、`E`、`ND` 路径。服务端把每次增量写进 `choices[0].text`，序列化为 SSE 的 `data:` 事件。这里选文本补全接口。聊天接口组织消息的字段另见[投机篇的客户端采集口径](投机解码与流式指标.md)。只列本例要观察的三个字段，假设每轮独立送到客户端，并开启 `stream_options.include_usage`。

| 客户端读到的事件 | text | finish_reason | 这时候看得到什么 |
| --- | --- | --- | --- |
| 第一轮的选择项 | 空字符串 | null | 模型已给出 ID，页面还没有内容 |
| 第二轮的选择项 | O | null | 第一个可见字符出现 |
| 第三轮的选择项 | K | stop | 拼上这一段后得到 OK |
| usage 事件 | 无选择项 | 无选择项 | completion_tokens 为 3 |
| [DONE] | 无选择项 | 无选择项 | 本次 SSE 流结束 |

为什么第一轮能有空文本事件？这个接口跳过初始空块要同时满足文本空、token ID 列表空等条件。第一轮已有 11380，服务可以发出一个空 `text` 的选择项。它按输出 ID 的个数累计 `completion_tokens`；`ND` 补全了停止串，也占本例中的一个生成位置。最后的 `[DONE]` 是服务端写出的流结束标记，在模型的三个 ID 之外。[流式选择项的过滤和记数](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/entrypoints/openai/completion/serving.py#L360-L443) · [附加 usage 和结束标记](https://github.com/vllm-project/vllm/blob/5df63a72/vllm/entrypoints/openai/completion/serving.py#L445-L503)

如果测量对象是用户等待首个可见文本的时间，起点取客户端发送请求，终点取客户端读到第一个非空文本增量。本例终点是收到 `O`。另一个探针可以记录采样器选中 11380 的时刻，还有一个探针可以记录收到第一个完整 SSE 事件的时刻。把这些时刻按同一请求配对，才能分辨等待来自模型执行、停止串缓冲，还是 API 与客户端之间的传输。本例只确定先后；耗时须用实际服务和客户端分别记录。事件还可能在传输中被拆开或合并，计数应以解析完毕的事件和字段为准。[项目中的真实 HTTP/SSE 缓冲实验](https://github.com/Tflowers-0129/inference-wiki/blob/main/experiments/sse-buffering.py)

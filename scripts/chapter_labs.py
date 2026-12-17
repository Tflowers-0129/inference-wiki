"""Single source for lesson fragments and their portable Markdown entry points."""
from pathlib import Path
import re

SCRIPTS = Path(__file__).resolve().parent
SITE = 'https://tflowers-0129.github.io/inference-wiki/'
LABS = {
    'BATCH_ROWS': ('batch-rows', '三条请求的 KV 写到哪里？'),
    'LAYER_MIX': ('layer-mix', '从 Q、K、V 到专家选择'),
    'SPEC_PLAYER': ('spec-player', '接受几个候选会影响下一轮吗？'),
    'REJECTION_LAB': ('rejection-lab', '拒绝采样与概率校正'),
    'SPEC_STREAM': ('spec-stream', '成组输出与流式指标'),
    'GRAPH_REPLAY': ('graph-replay', '同一张图怎样处理两组输入？'),
    'DPLB_LAB': ('dplb-lab', '为新请求选择实例'),
    'EPLB_LAB': ('eplb-lab', '热度变化与专家副本放置'),
    'EP_LAB': ('ep-lab', '专家任务与激活副本'),
    'EP_TIMELINE': ('ep-timeline', '比较通信和专家计算时序'),
    'CP_SLOTS': ('cp-slots', 'DCP 把 KV 写到哪张卡？'),
    'CP_MERGE': ('cp-merge', '逐步归并一行 Attention'),
    'PD_RECOVERY': ('pd-recovery', 'KV 传输失败后怎样恢复请求？'),
    'KV_CACHE_LAB': ('kv-cache-lab', 'KV Cache 实验室 · 算容量、读量与页引用'),
    'KV_DECODE_PLAYER': ('kv-decode-player', '跟着一个位置查 KV 地址'),
    'OFFLOAD_LAB': ('offload-lab', 'TopK 缓存与地址实验室'),
    'POOL_WALK': ('pool-walk', '两次 SQL 补全怎样复用前缀 KV'),
    'POOL_PREFIX': ('pool-prefix', '匹配连续前缀'),
    'POOL_TIMELINE': ('pool-timeline', '四种存取时序与等待'),
    'POOL_HANDOFF_CLOCK': ('pool-handoff-clock', 'P 发布与 D 分片接收'),
    'POOL_ROUTING': ('pool-routing', '比较排队、远端取回和重算'),
    'POOL_TRANSFER': ('pool-transfer', '每一步传到哪里、传多少字节？'),
    'QUANT_CALIBRATION': ('quant-calibration', '校准数据怎样影响量化结果？'),
    'QUANT_UNPACK': ('quant-unpack', '从 32 位整数里读出 4 位权重'),
    'DBO_PLAYER': ('dbo-player', '两个微批的通信与计算'),
    'PP_PIPELINE': ('pp-pipeline', '两段流水线的忙闲与等待'),
    'CAPACITY_QUEUE': ('capacity-queue', '限制并发后，多久能看到第一段文字？'),
    'GOODPUT_LAB': ('goodput-lab', '调整服务目标与达标请求数'),
    'SAMPLING_DRAW': ('sampling-draw-lab', '同一个随机数会选中哪个 Token？'),
    'SAMPLING_STREAM': ('sampling-stream', '选出 ID 后，客户端何时看到文字？'),
}
MARKER = re.compile(r'^<!-- ([A-Z_]+) -->$', re.MULTILINE)


def fragment(name):
    anchor, _ = LABS[name]
    file = {'SPEC_STREAM': 'spec-player', 'SAMPLING_DRAW': 'sampling-draw'}.get(name, anchor)
    body = (SCRIPTS / (file + '.html')).read_text(encoding='utf-8')
    if name in ('SPEC_PLAYER', 'SPEC_STREAM'):
        split = body.index('<section class="spec-lab" id="spec-stream"')
        body = body[:split] if name == 'SPEC_PLAYER' else body[split:]
    if f'id="{anchor}"' not in body:
        raise ValueError(f'{name} 缺少入口 {anchor}')
    return body


def portable_labs(markdown, page):
    """Keep local fragment links useful even in readers that hide HTML comments."""
    def entry(match):
        anchor, title = LABS[match[1]]
        return f'<a id="{anchor}"></a>\n\n[在线操作 · {title}]({SITE}{page}#{anchor})'
    return MARKER.sub(entry, markdown)

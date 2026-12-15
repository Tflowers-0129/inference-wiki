#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render this Wiki's controlled Markdown subset with the Python standard library.

Supported blocks: paragraphs, headings, flat lists, quotes, fenced code, tables,
and standalone local SVG/PNG figures. The chapter manuscripts remain the source.
"""
from pathlib import Path
import html
import hashlib
import re
from image_assets import image_dimensions, resolve_asset, rewrite_local_link

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'
CHAPTERS = [
    ('execution', '从一轮调度到一次前向.md', '从一轮调度到一次前向', '从一轮调度<br><span>到一次前向</span>'),
    ('model-layers', '模型层中的Attention与MoE.md', '模型的一层：Attention、FFN 与 MoE', '一条 Token 怎样走过模型的一层<br><span>Attention、FFN 与 MoE</span>'),
    ('speculation', '投机解码与流式指标.md', '投机解码：调度、元数据与流式时延', '投机解码<br><span>与流式指标</span>'),
    ('graph-mode', '图模式与异步执行.md', '图模式：捕获、回放与异步执行', '图模式<br><span>捕获、回放与异步执行</span>'),
    ('load-balancing', '负载均衡与专家并行.md', '负载均衡：DPLB 与 EPLB', '负载均衡<br><span>DPLB 与 EPLB</span>'),
    ('ep-communication', 'EP通信与通算融合.md', 'EP 通信与计算重叠：算子选择与融合执行', 'EP 通信与计算重叠<br><span>算子选择与融合执行</span>'),
    ('context-parallel', '上下文并行与Attention归并.md', '上下文并行：KV 分片与 Attention 归并', '上下文并行<br><span>KV 分片与 Attention 归并</span>'),
    ('pd-disaggregation', 'PD分离系统与KV生命周期.md', 'PD 分离系统：请求交接与 KV 生命周期', 'PD 分离系统<br><span>请求交接与 KV 生命周期</span>'),
    ('kv-cache-layouts', 'KV缓存布局与递归状态.md', 'KV 缓存布局与递归状态', 'KV 缓存布局<br><span>与递归状态</span>'),
    ('sparse-offload', '稀疏KV卸载与HiSparse.md', '稀疏 KV：Decode Offload 与 HiSparse', '稀疏 KV 卸载<br><span>与 HiSparse</span>'),
    ('kv-pooling', 'KV池化与跨机PD.md', 'KV 池化：单机混部与跨机 PD', 'KV 池化<br><span>单机混部与跨机 PD</span>'),
    ('quantization', '量化推理与算子执行.md', '量化推理：位宽、尺度与算子执行', '量化推理<br><span>位宽、尺度与算子执行</span>'),
    ('dbo', '微批次流水与DBO.md', '微批次流水：两批 MoE 工作怎样重叠', '微批次流水<br><span>两批 MoE 工作怎样重叠</span>'),
    ('tp-pp', '张量并行与流水线并行.md', '张量并行与流水线并行', '张量并行与流水线并行<br><span>一条请求怎样走过多张卡</span>'),
    ('serving-capacity', '显存预算与服务容量.md', '显存预算与服务容量', '显存预算与服务容量<br><span>从 KV 页数算到达标请求数</span>'),
    ('sampling-output', '从logits到流式文本.md', '从 logits 到流式文本', '从 logits 到流式文本<br><span>一行分数怎样变成客户端文字</span>'),
]
LINKS = {name: key + '.html' for key, name, *_ in CHAPTERS}
LINKS['LLM推理调度与执行.md'] = 'index.html'
TOKEN = re.compile(r'(`[^`]+`|\[[^\[\]\n]+\]\([^)]+\)|\*\*.+?\*\*)')


def asset_url(name):
    digest = hashlib.sha256((DIST / name).read_bytes()).hexdigest()[:8]
    return name + '?rev=' + digest


def chapter_navigation(current, local_links):
    chapters = [('index', '调度、PD 与 KV')] + [(slug, title) for slug, _, title, _ in CHAPTERS]
    items = []
    for slug, title in chapters:
        label = f'<span>{html.escape(title)}</span>'
        if slug == current:
            items.append(f'<details class="wiki-chapter-current" data-nav-chapter="{slug}" open><summary aria-current="page">{label}</summary><nav class="main-nav chapter-nav" aria-label="本章目录">{local_links}</nav></details>')
        else:
            items.append(f'<a class="wiki-chapter-link" data-nav-chapter="{slug}" href="{slug}.html">{label}</a>')
    return '<nav class="main-nav wiki-chapters" aria-label="学习篇章">' + ''.join(items) + '</nav>'


def inline(source):
    result = []
    for part in TOKEN.split(source):
        if part.startswith('`') and part.endswith('`'):
            result.append('<code>' + html.escape(part[1:-1]) + '</code>')
        elif part.startswith('**') and part.endswith('**'):
            result.append('<strong>' + inline(part[2:-2]) + '</strong>')
        elif part.startswith('[') and (link := re.fullmatch(r'\[([^\[\]\n]+)\]\(([^)]+)\)', part)):
            label, url = link.groups()
            url = LINKS.get(url, rewrite_local_link(url))
            external = ' target="_blank" rel="noopener"' if url.startswith('https://') else ''
            result.append(f'<a class="inline-source" href="{html.escape(url, quote=True)}"{external}>{inline(label)}</a>')
        else:
            result.append(html.escape(part))
    return ''.join(result)


def figure(alt, reference, mobile_reference=None):
    path = resolve_asset(reference, ROOT / 'content', DIST / 'assets')
    width, height = image_dimensions(path)
    original = path.suffix.lower() == '.png'
    label = '原图（PNG）' if original else '矢量图源（SVG）'
    alt = html.escape(f'{label}：{alt}' if original else alt, quote=True)
    fits_phone = not original and width <= 350
    width, height = (format(value, '.15f').rstrip('0').rstrip('.') for value in (width, height))
    figure_class = "diagram-figure technical-figure" + (" raster-figure" if original else "")
    if fits_phone:
        figure_class += " compact-figure"
    src = asset_url("assets/" + path.name)
    image = f'<img width="{width}" height="{height}" src="{src}" alt="{alt}" loading="lazy">'
    if mobile_reference:
        mobile = resolve_asset(mobile_reference, ROOT / 'content', DIST / 'assets')
        mobile_width, mobile_height = image_dimensions(mobile)
        mobile_src = asset_url("assets/" + mobile.name)
        figure_class += " responsive-figure"
        image = (f'<picture><source media="(max-width: 900px)" srcset="{mobile_src}" '
                 f'width="{mobile_width:g}" height="{mobile_height:g}">{image}</picture>')
    scroll_hint = '' if fits_phone or mobile_reference else '；窄屏可横向滚动'
    return f'<figure class="{figure_class}"><a class="diagram-expand" href="{src}" target="_blank" rel="noopener" title="打开完整{label}">{image}</a><figcaption>{alt}<em>{label}；点击查看完整图源{scroll_hint} ↗</em></figcaption></figure>'


LAB_FRAGMENTS = {
    '<!-- POOL_HANDOFF_CLOCK -->': 'pool-handoff-clock.html',
    '<!-- POOL_TIMELINE -->': 'pool-timeline.html',
    '<!-- GRAPH_REPLAY -->': 'graph-replay.html',
    '<!-- POOL_TRANSFER -->': 'pool-transfer.html',
    '<!-- POOL_ROUTING -->': 'pool-routing.html',
    '<!-- GOODPUT_LAB -->': 'goodput-lab.html',
    '<!-- SAMPLING_DRAW -->': 'sampling-draw.html',
    '<!-- REJECTION_LAB -->': 'rejection-lab.html',
    '<!-- CP_MERGE -->': 'cp-merge.html',
    '<!-- PD_RECOVERY -->': 'pd-recovery.html',
    '<!-- QUANT_CALIBRATION -->': 'quant-calibration.html',
    '<!-- PP_PIPELINE -->': 'pp-pipeline.html',
    '<!-- CAPACITY_QUEUE -->': 'capacity-queue.html',
}


def render_markdown(source, key):
    lines = source.splitlines()
    if lines and lines[0].startswith('# '):
        lines = lines[1:]
    parts, headings, paragraph = [], [], []
    section_open = False
    explicit_section_id = None
    numbered_sections = 0
    spec_player = spec_stream = ''
    lb_panels = {kind: (ROOT / 'scripts' / f'{kind}-lab.html').read_text(encoding='utf-8') for kind in ('dplb', 'eplb')} if key == 'load-balancing' else {}
    offload_lab = (ROOT / 'scripts' / 'offload-lab.html').read_text(encoding='utf-8') if key == 'sparse-offload' else ''
    ep_lab = (ROOT / 'scripts' / 'ep-lab.html').read_text(encoding='utf-8') if key == 'ep-communication' else ''
    ep_timeline = (ROOT / 'scripts' / 'ep-timeline.html').read_text(encoding='utf-8') if key == 'ep-communication' else ''
    kv_decode_player = (ROOT / 'scripts' / 'kv-decode-player.html').read_text(encoding='utf-8') if key == 'kv-cache-layouts' else ''
    pool_walk = (ROOT / 'scripts' / 'pool-walk.html').read_text(encoding='utf-8') if key == 'kv-pooling' else ''
    pool_prefix = (ROOT / 'scripts' / 'pool-prefix.html').read_text(encoding='utf-8') if key == 'kv-pooling' else ''
    dbo_player = (ROOT / 'scripts' / 'dbo-player.html').read_text(encoding='utf-8') if key == 'dbo' else ''
    figure_summary = None
    mobile_figure = None
    if key == 'speculation':
        fragment = (ROOT / 'scripts' / 'spec-player.html').read_text(encoding='utf-8')
        split = fragment.index('<section class="spec-lab" id="spec-stream"')
        spec_player, spec_stream = fragment[:split], fragment[split:]

    def flush():
        if paragraph:
            parts.append('<p>' + inline(' '.join(paragraph)) + '</p>')
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            flush(); i += 1; continue
        if line == '<!-- SPEC_PLAYER -->':
            flush(); parts.append(spec_player); i += 1; continue
        if line == '<!-- SPEC_STREAM -->':
            flush()
            if section_open:
                parts.append('</section>')
                section_open = False
            parts.append(spec_stream)
            i += 1; continue
        if line == '<!-- KV_DECODE_PLAYER -->':
            flush(); parts.append(kv_decode_player); i += 1; continue
        if line == '<!-- POOL_WALK -->':
            flush(); parts.append(pool_walk); i += 1; continue
        if line == '<!-- POOL_PREFIX -->':
            flush(); parts.append(pool_prefix); i += 1; continue
        if filename := LAB_FRAGMENTS.get(line):
            flush()
            parts.append((ROOT / 'scripts' / filename).read_text(encoding='utf-8'))
            i += 1
            continue
        if line == '<!-- DBO_PLAYER -->':
            flush(); parts.append(dbo_player); i += 1; continue
        if line == '<!-- OFFLOAD_LAB -->':
            flush(); parts.append(offload_lab); i += 1; continue
        if line == '<!-- EP_LAB -->':
            flush(); parts.append(ep_lab); i += 1; continue
        if line == '<!-- EP_TIMELINE -->':
            flush(); parts.append(ep_timeline); i += 1; continue
        if line in ('<!-- DPLB_LAB -->', '<!-- EPLB_LAB -->'):
            flush(); parts.append(lb_panels.get('dplb' if 'DPLB' in line else 'eplb', '')); i += 1; continue
        if match := re.fullmatch(r'<!-- DETAILS: (.+) -->', line):
            flush(); parts.append('<details class="execution-source-details"><summary>' + html.escape(match.group(1)) + '</summary>'); i += 1; continue
        if line == '<!-- /DETAILS -->':
            flush(); parts.append('</details>'); i += 1; continue
        if match := re.fullmatch(r'<!-- COLLAPSIBLE_FIGURE: (.+) -->', line):
            flush(); figure_summary = match.group(1); i += 1; continue
        # The image syntax keeps the alternate SVG in the downloadable source bundle.
        if match := re.fullmatch(r'<!-- MOBILE_FIGURE: !\[[^\]]*\]\(([^)]+)\) -->', line):
            flush(); mobile_figure = match.group(1); i += 1; continue
        if anchor := re.fullmatch(r'<a id="([a-z][a-z0-9-]*)"( data-section)?></a>', line):
            flush()
            if anchor[2]:
                explicit_section_id = anchor[1]
            else:
                parts.append(line)
            i += 1
            continue
        if line.startswith('```'):
            flush(); code = []; i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code.append(lines[i]); i += 1
            parts.append('<pre class="source-code"><code>' + html.escape('\n'.join(code)) + '</code></pre>')
            i += 1; continue
        if match := re.match(r'^(#{2,3}) (.+)$', line):
            flush(); marks, title = match.groups()
            if marks == '##':
                if section_open:
                    parts.append('</section>')
                if explicit_section_id is None:
                    numbered_sections += 1
                    identifier = f'{key}-{numbered_sections}'
                else:
                    identifier = explicit_section_id
                    explicit_section_id = None
                headings.append((identifier, title))
                parts.append(f'<section class="lesson observed" id="{identifier}" data-title="{html.escape(title, quote=True)}"><h2>{inline(title)}</h2>')
                section_open = True
            else:
                parts.append('<h3>' + inline(title) + '</h3>')
            i += 1; continue
        if match := re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)', line):
            flush(); rendered = figure(*match.groups(), mobile_reference=mobile_figure)
            mobile_figure = None
            if figure_summary:
                rendered = '<details class="chapter-figure-details"><summary>' + html.escape(figure_summary) + '</summary>' + rendered + '</details>'
                figure_summary = None
            parts.append(rendered); i += 1; continue
        if line.startswith('>'):
            flush(); quote = []
            while i < len(lines) and lines[i].strip().startswith('>'):
                quote.append(lines[i].strip()[1:].strip()); i += 1
            parts.append('<blockquote class="chapter-scope"><p>' + inline(' '.join(quote)) + '</p></blockquote>')
            continue
        if line.startswith('|') and i + 1 < len(lines) and re.fullmatch(r'[| :\-]+', lines[i + 1].strip()):
            flush()
            headers = [cell.strip() for cell in line.strip('|').split('|')]
            parts.append('<div class="comparison-table"><table><thead><tr>' + ''.join('<th>' + inline(c) + '</th>' for c in headers) + '</tr></thead><tbody>')
            i += 2
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [cell.strip() for cell in lines[i].strip().strip('|').split('|')]
                if len(cells) != len(headers):
                    raise ValueError(f'Inconsistent chapter table: {lines[i]}')
                parts.append('<tr>' + ''.join('<td>' + inline(c) + '</td>' for c in cells) + '</tr>')
                i += 1
            parts.append('</tbody></table></div>'); continue
        if re.match(r'^(?:- |\d+\. )', line):
            flush(); ordered = bool(re.match(r'^\d+\. ', line)); tag = 'ol' if ordered else 'ul'
            parts.append('<' + tag + ' class="chapter-list">')
            pattern = r'^\d+\. (.*)' if ordered else r'^- (.*)'
            while i < len(lines) and (match := re.match(pattern, lines[i].strip())):
                parts.append('<li>' + inline(match[1]) + '</li>'); i += 1
            parts.append('</' + tag + '>'); continue
        paragraph.append(line); i += 1
    flush()
    if section_open:
        parts.append('</section>')
    return '\n'.join(parts), headings


# Each lab is loaded only on its own chapter. Script order matters for step controls.
CHAPTER_LABS = {
    'graph-mode': ('graph-replay', '逐步回放同一张四行图', ['lesson-steps.css', 'lesson-steps.js', 'graph-replay.css', 'graph-replay.js']),
    'kv-pooling': ('pool-transfer', '逐跳对照 KV 的流向和字节', ['lesson-steps.css', 'lesson-steps.js', 'pool-transfer.css', 'pool-transfer.js', 'pool-timeline-model.js', 'pool-timeline.js']),
    'speculation': ('rejection-lab', '逐次提议、接受与校正', ['rejection-lab.css', 'rejection-lab.js']),
    'context-parallel': ('cp-merge', '逐步归并一行 Attention', ['lesson-steps.css', 'lesson-steps.js', 'cp-merge.js']),
    'pd-disaggregation': ('pd-recovery', '逐步看坏页与请求恢复', ['pd-recovery.css', 'pd-recovery.js']),
    'quantization': ('quant-calibration', '从校准样本走到部署输出', ['quant-calibration.css', 'quant-calibration.js']),
    'tp-pp': ('pp-pipeline', '两段流水线的忙闲与等待', ['pp-pipeline.css', 'pp-pipeline.js']),
    'serving-capacity': ('capacity-queue', '跟踪并发许可与首字等待', ['lesson-steps.css', 'lesson-steps.js', 'capacity-queue.js']),
    'sampling-output': ('sampling-draw-lab', '用一个抽数选 Token', ['sampling-draw.css', 'sampling-draw.js']),
}


def build_chapters():
    for key, name, title, display_title in CHAPTERS:
        source = (ROOT / 'content' / name).read_text(encoding='utf-8')
        body, headings = render_markdown(source, key)
        local_nav = ''.join(f'<a href="#{identifier}">{html.escape(label)}</a>' for identifier, label in headings)
        if key == 'speculation':
            player_links = '<a href="#spec-player">投机验证播放器</a><a href="#spec-stream">流式指标实验室</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("spec.css")}"><link rel="stylesheet" href="{asset_url("spec-scene.css")}"><script defer src="{asset_url("spec-model.js")}"></script><script defer src="{asset_url("spec-scene.js")}"></script><script defer src="{asset_url("spec-app.js")}"></script>'
            next_link = '<a href="graph-mode.html#graph-mode-1">继续：同样四行，为什么能复用图？ →</a>'
            action = '<a class="primary-button" href="#spec-player">逐步看接受与回退 →</a><a class="text-button" href="#spec-stream">对照 ITL 与 TPOT ↓</a>'
        elif key == 'graph-mode':
            player_links = ''
            extra = ''
            next_link = '<a href="ep-communication.html#ep-communication-6">继续：跨 DP 怎样统一图档位 →</a>'
            action = '<a class="primary-button" href="#graph-mode-1">从一次图回放开始 →</a><a class="text-button" href="#target-draft-graphs">对照 Target 与 Draft ↓</a>'
        elif key == 'execution':
            player_links = ''
            extra = ''
            next_link = '<a href="model-layers.html">继续：看一条 Token 怎样走过模型的一层 →</a>'
            action = '<a class="primary-button" href="#execution-1">跟三条请求走一轮 →</a><a class="text-button" href="#execution-5">看一份 tiling 计划怎么来 ↓</a>'
        elif key == 'model-layers':
            player_links = ''
            extra = f'<link rel="stylesheet" href="{asset_url("model-layers.css")}">'
            next_link = '<a href="speculation.html">继续：投机解码与流式指标 →</a>'
            action = '<a class="primary-button" href="#model-family-timeline">看各模型系列怎样演进 →</a><a class="text-button" href="#ascend-attention-operators">查 Ascend 后端与算子 ↓</a><a class="text-button" href="#model-layers-1">跟一条 Token 走完一层 ↓</a>'
        elif key == 'load-balancing':
            player_links = '<a href="#dplb-lab">DPLB 请求分发</a><a href="#eplb-lab">EPLB rank 泳道</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("lb.css")}"><script defer src="{asset_url("lb-model.js")}"></script><script defer src="{asset_url("lb-app.js")}"></script>'
            next_link = '<a href="ep-communication.html">继续：EP 通信与计算重叠 →</a>'
            action = '<a class="primary-button" href="#dplb-lab">分发一批新请求 →</a><a class="text-button" href="#eplb-lab">对照专家放置与 rank 泳道 ↓</a>'
        elif key == 'sparse-offload':
            player_links = '<a href="#offload-lab">TopK 缓存与地址实验室</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("offload.css")}"><script defer src="{asset_url("offload-model.js")}"></script><script defer src="{asset_url("offload-app.js")}"></script>'
            next_link = '<a href="kv-pooling.html">继续：KV 池化与跨机 PD →</a>'
            action = '<a class="primary-button" href="#offload-lab">解析一次 TopK →</a><a class="text-button" href="#sparse-offload-8">看 HiSparse 依赖泳道 ↓</a>'
        elif key == 'ep-communication':
            player_links = '<a href="#ep-lab">专家任务与激活副本实验室</a><a href="#ep-timeline">MC2 / Fused-MC2 模拟 profiling</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("ep.css")}"><link rel="stylesheet" href="{asset_url("ep-timeline.css")}"><script defer src="{asset_url("ep-model.js")}"></script><script defer src="{asset_url("ep-app.js")}"></script><script defer src="{asset_url("ep-timeline-model.js")}"></script><script defer src="{asset_url("ep-timeline-app.js")}"></script>'
            next_link = '<a href="context-parallel.html">继续：上下文并行与 Attention 归并 →</a>'
            action = '<a class="primary-button" href="#ep-communication-1">看专家任务怎样分发 →</a><a class="text-button" href="#ep-timeline">对照 MC2 与 Fused-MC2 泳道 ↓</a>'
        elif key == 'context-parallel':
            player_links = ''
            extra = ''
            next_link = '<a href="pd-disaggregation.html">继续：PD 分离系统与 KV 生命周期 →</a>'
            action = '<a class="primary-button" href="#context-parallel-1">看四张卡怎样分两组 KV →</a><a class="text-button" href="#context-parallel-7">手算两份 Attention 怎样合并 ↓</a>'
        elif key == 'pd-disaggregation':
            player_links = ''
            extra = ''
            next_link = '<a href="kv-cache-layouts.html">继续：KV 缓存布局与递归状态 →</a>'
            action = '<a class="primary-button" href="#pd-disaggregation-1">跟一条请求找到两端的页 →</a><a class="text-button" href="#pd-disaggregation-3">看拉取式交接 ↓</a>'
        elif key == 'kv-cache-layouts':
            player_links = '<a href="#kv-decode-player">KV 寻址播放器</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("kv-decode.css")}"><script defer src="{asset_url("kv-decode-model.js")}"></script><script defer src="{asset_url("kv-decode-app.js")}"></script>'
            next_link = '<a href="sparse-offload.html">继续：稀疏 KV 卸载与 HiSparse →</a>'
            action = '<a class="primary-button" href="#kv-cache-layouts-3">跟一个 Token 找到它的 KV 页 →</a><a class="text-button" href="#kv-cache-layouts-7">按后端查缓存形状 ↓</a>'
        elif key == 'kv-pooling':
            player_links = '<a href="#pool-timeline">四种存取时序与等待</a><a href="#pool-handoff-clock">P 发布与 D 分片接收</a><a href="#pool-walk">两次 SQL 补全怎样复用前缀 KV</a><a href="#pool-prefix">三块前缀能接上几块？</a><a href="#pool-routing">排队、远端取回或重算</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("pool-walk.css")}"><script defer src="{asset_url("pool-walk.js")}"></script><link rel="stylesheet" href="{asset_url("pool-routing.css")}"><script defer src="{asset_url("pool-routing.js")}"></script>'
            next_link = '<a href="quantization.html">继续阅读量化推理 →</a>'
            action = '<a class="primary-button" href="#kv-pooling-1">查看两台机器的共享 KV 池 →</a><a class="text-button" href="#pool-timeline">四种存取时序与等待</a><a href="#pool-handoff-clock">P 发布与 D 分片接收</a><a href="#pool-walk">两次 SQL 补全怎样复用前缀 KV ↓</a>'
        elif key == 'quantization':
            player_links = ''
            extra = ''
            next_link = '<a href="dbo.html">继续阅读微批次流水与 DBO →</a>'
            action = '<a class="primary-button" href="#quantization-1">算一次量化点积 →</a><a class="text-button" href="#quantization-2">看线性层如何执行 ↓</a>'
        elif key == 'dbo':
            player_links = '<a href="#dbo-player">两个微批的通信与计算</a>'
            extra = f'<link rel="stylesheet" href="{asset_url("dbo-player.css")}"><script defer src="{asset_url("dbo-player.js")}"></script>'
            next_link = '<a href="tp-pp.html">继续读一条请求怎样走过多张卡 →</a>'
            action = '<a class="primary-button" href="#dbo-1">看一个批次怎样拆开 →</a><a class="text-button" href="#dbo-player">逐步比较两批何时完成 ↓</a>'
        elif key in ('tp-pp', 'serving-capacity', 'sampling-output'):
            player_links = extra = ''
            if key == 'serving-capacity':
                extra = f'<link rel="stylesheet" href="{asset_url("goodput-lab.css")}"><script defer src="{asset_url("goodput-lab.js")}"></script>'
                player_links = '<a href="#goodput-lab">调整服务目标</a>'
            first_action, following, next_label = {
                'tp-pp': ('跟一行激活走过两张卡', 'serving-capacity.html', '算显存预算与达标请求数'),
                'serving-capacity': ('从一张卡的 KV 预算算起', 'sampling-output.html', '看分数怎样变成文字'),
                'sampling-output': ('从一次采样开始', 'speculation.html#spec-stream', '看成组输出怎样改变客户端间隔'),
            }[key]
            action = f'<a class="primary-button" href="#{headings[0][0]}">{first_action} →</a>'
            next_link = f'<a href="{following}">{next_label} →</a>'
        else:
            raise ValueError(f'Unknown chapter: {key}')
        if key in CHAPTER_LABS:
            anchor, label, assets = CHAPTER_LABS[key]
            player_links += f'<a href="#{anchor}">{label}</a>'
            for asset in assets:
                url = asset_url(asset)
                if asset.endswith('.css'):
                    extra += f'<link rel="stylesheet" href="{url}">'
                else:
                    extra += f'<script defer src="{url}"></script>'
        chapter_nav = chapter_navigation(key, player_links + local_nav)
        reading_css = asset_url('reading.css') if 'responsive-figure' in body else 'reading.css'
        page = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="{html.escape(title)}：结合源码、图解和算例，说明推理时的数据流与执行顺序。"><title>{html.escape(title)} · Inference Wiki</title><link rel="icon" href="assets/favicon.svg"><link rel="stylesheet" href="style.css"><link rel="stylesheet" href="{reading_css}"><link rel="stylesheet" href="{asset_url("chapters.css")}"><script defer src="{asset_url("chapter.js")}"></script>{extra}</head>
<body><div class="reading-progress" id="readingProgress"></div>
<aside class="sidebar" id="sidebar"><a class="brand" href="index.html"><span class="brand-mark"><i></i><i></i><i></i></span><span>Inference<span class="brand-sub">图解推理系统</span></span><b>WIKI</b></a><button class="search-trigger" data-search>搜索本章 <kbd>⌘ K</kbd></button><div class="nav-group-label">学习篇章</div>{chapter_nav}</aside>
<div class="page-shell"><header class="topbar"><button class="mobile-menu" id="menuToggle" aria-label="展开目录" aria-expanded="false">☰</button><div class="breadcrumb"><a href="index.html">推理系统</a><span>/</span><strong>{html.escape(title)}</strong></div><a class="source-link" href="{key}.md" download>下载本章 Markdown ↗</a></header>
<main><header class="chapter-hero"><h1>{display_title}</h1><div class="hero-actions">{action}</div></header><div class="article-layout"><article class="chapter-article">{body}<nav class="chapter-next" aria-label="继续阅读"><a href="index.html#downloads">← 按问题选章节</a>{next_link}</nav><a class="download-source" href="technical-wiki-source.zip" download>下载全部 Markdown 与图源（SVG / PNG） ↓</a></article><aside class="page-toc"><span>本章目录</span>{player_links}{local_nav}</aside></div></main></div>
<dialog id="searchDialog"><div class="search-dialog-input"><input id="searchInput" type="search" aria-label="搜索本章知识点" placeholder="搜索本章内容"><button id="closeSearch" aria-label="关闭搜索">Esc</button></div><div id="searchResults" class="search-results"></div></dialog></body></html>'''
        (DIST / (key + '.html')).write_text(page, encoding='utf-8')
    print(f'已从 Markdown 生成 {len(CHAPTERS)} 篇图解网页。')


if __name__ == '__main__':
    build_chapters()

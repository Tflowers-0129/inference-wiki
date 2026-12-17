#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check all Wiki pages, cross-page anchors, player bindings and portable downloads."""
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
import zipfile
from chapter_labs import SITE, LABS, MARKER
from image_assets import SOURCE_MANIFEST, image_dimensions, resolve_asset, source_manifest

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'
DOWNLOADS = {
    'LLM推理调度与执行.md': 'source.md',
    '从一轮调度到一次前向.md': 'execution.md',
    '模型层中的Attention与MoE.md': 'model-layers.md',
    'KV缓存布局与递归状态.md': 'kv-cache-layouts.md',
    '投机解码与流式指标.md': 'speculation.md',
    '图模式与异步执行.md': 'graph-mode.md',
    '负载均衡与专家并行.md': 'load-balancing.md',
    'EP通信与通算融合.md': 'ep-communication.md',
    '上下文并行与Attention归并.md': 'context-parallel.md',
    'PD分离系统与KV生命周期.md': 'pd-disaggregation.md',
    '稀疏KV卸载与HiSparse.md': 'sparse-offload.md',
    'KV池化与跨机PD.md': 'kv-pooling.md',
    '量化推理与算子执行.md': 'quantization.md',
    '微批次流水与DBO.md': 'dbo.md',
    '张量并行与流水线并行.md': 'tp-pp.md',
    '显存预算与服务容量.md': 'serving-capacity.md',
    '从logits到流式文本.md': 'sampling-output.md',
}


# Backend names such as attention_v1.py remain valid under ModelRunnerV2.
LEGACY_RUNNER = re.compile(r"ModelRunnerV1|MRv1|worker/v1/|gpu_model_runner\.py", re.IGNORECASE)


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.references, self.scripts = [], [], []
        self.chapter_order, self.expanded_chapters = [], []
        self.feed(path.read_text(encoding='utf-8'))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if chapter := attrs.get('data-nav-chapter'):
            self.chapter_order.append(chapter)
            if tag == 'details' and 'open' in attrs:
                self.expanded_chapters.append(chapter)
        if attrs.get('id'):
            self.ids.append(attrs['id'])
        for attribute in ('src', 'href', 'poster'):
            if attrs.get(attribute):
                self.references.append(attrs[attribute])
        if tag == 'script' and attrs.get('src'):
            self.scripts.append(attrs['src'])


def main():
    errors = []
    pages = {p.resolve():Page(p) for p in DIST.glob('*.html')}

    def check_reference(reference, base, current=None):
        if reference.startswith(SITE):
            reference = reference[len(SITE):]
            base = DIST
        parsed = urlsplit(reference)
        if parsed.scheme or parsed.netloc:
            return
        if parsed.path.startswith('/'):
            errors.append(f'资源应支持仓库子路径：{reference}')
            return
        if base.resolve() == DIST.resolve() and '..' in Path(parsed.path).parts:
            errors.append(f'网页资源不应依赖上级目录：{reference}')
            return
        target = (base / unquote(parsed.path)).resolve() if parsed.path else current
        if parsed.path and (not target or not target.is_file()):
            errors.append(f'缺少本地资源：{reference}')
        if parsed.fragment and target in pages and unquote(parsed.fragment) not in pages[target].ids:
            errors.append(f'缺少锚点：{target.name}#{parsed.fragment}')

    for path, page in pages.items():
        if LEGACY_RUNNER.search(path.read_text(encoding="utf-8")):
            errors.append(f"{path.name} 教学调用链应使用 ModelRunnerV2")
        expected_order = ['index', 'execution', 'model-layers', 'kv-cache-layouts', 'speculation', 'graph-mode', 'load-balancing', 'ep-communication', 'context-parallel', 'pd-disaggregation', 'sparse-offload', 'kv-pooling', 'quantization', 'dbo', 'tp-pp', 'serving-capacity', 'sampling-output']
        if page.chapter_order != expected_order:
            errors.append(f'{path.name} 学习篇章顺序不一致，预期为 {", ".join(expected_order)}')
        if page.expanded_chapters != [path.stem]:
            errors.append(f'{path.name} 应默认只展开当前章的目录')
        for identifier, count in Counter(page.ids).items():
            if count > 1:
                errors.append(f'{path.name} 重复 id：{identifier}')
        for reference in page.references:
            check_reference(reference,DIST,path)
        for script in page.scripts:
            js = DIST / unquote(urlsplit(script).path)
            if not js.is_file():
                continue
            for identifier in re.findall(r"(?:\$|byId)\(['\"]([^'\"]+)['\"]\)",js.read_text(encoding='utf-8')):
                if identifier not in page.ids:
                    errors.append(f'{path.name} 的 {script} 引用缺失 DOM：{identifier}')
    # Manually maintained sections. Generated players are checked against their
    # manuscript markers below, in both the web page and each downloadable copy.
    for filename, anchors in {
        'index.html': ['first-three', 'simulator', 'scheduler', 'pdPlayer'],
        'speculation.html': ['spec-rejection'],
        'sampling-output.html': ['sampling-draw'],
        'kv-pooling.html': ['pool-pd-critical', 'pool-deployment', 'pool-dualpath', 'pool-bytes'],
    }.items():
        page = pages.get((DIST/filename).resolve())
        if not page or any(anchor not in page.ids for anchor in anchors):
            errors.append(f'{filename} 缺少播放器入口')
    for css in DIST.glob('*.css'):
        for reference in re.findall(r'url\(\s*["\']?([^"\')]+)',css.read_text(encoding='utf-8')):
            check_reference(reference.strip(),css.parent)

    def check_download(body, filename, manuscript):
        page, entries = player_entries[manuscript]
        for anchor in entries:
            if (body.count(f'<a id="{anchor}"></a>') != 1
                    or body.count(f']({SITE}{page}#{anchor})') != 1):
                errors.append(f'{filename} 应包含一个本地锚点和在线入口 {anchor}')
        anchors = set(re.findall(r'<a id="([^"]+)"', body))
        for label in re.findall(r'\]\(#([^)]+)\)', body):
            if label not in anchors:
                errors.append(f'{filename} 本地阅读锚点缺失 {label}')
        if MARKER.search(body):
            errors.append(f'{filename} 未转换的播放器占位符')

    all_images, manuscripts = set(), {}
    markers = Counter()
    player_entries = {}
    for name, download in DOWNLOADS.items():
        expected = None
        for path in (ROOT/'content'/name,DIST/download):
            if not path.is_file():
                errors.append(f'缺少正文 {path.name}；请运行 sync-content.py')
                continue
            body = path.read_text(encoding='utf-8')
            if path.parent == DIST:
                if name in player_entries:
                    check_download(body, path.name, name)
            else:
                names = MARKER.findall(body)
                markers.update(names)
                filename = 'index.html' if download == 'source.md' else Path(download).with_suffix('.html').name
                entries = [LABS[key][0] for key in names if key in LABS]
                player_entries[name] = (filename, entries)
                page = pages.get((DIST / filename).resolve())
                if not page or any(anchor not in page.ids for anchor in entries):
                    errors.append(f'{filename} 与正文的播放器入口不一致')
            if LEGACY_RUNNER.search(body):
                errors.append(f'{path.name} 教学调用链应使用 ModelRunnerV2')
            if re.search(r'\bv\d+\.\d+(?:\.\d+)?|\b[0-9a-f]{40}\b',body):
                errors.append(f'{path.name} 不应展示具体产品版本或提交号')
            images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)',body)
            names = {Path(urlsplit(ref).path).name for ref in images}
            if not names:
                errors.append(f'{path.name} 没有图解')
            if expected is None:
                expected = names
                manuscripts[name] = names
            elif names != expected:
                errors.append(f'{path.name} 图源未同步')
            all_images.update(names)
            for reference in images:
                try:
                    resolve_asset(reference, path.parent, DIST / 'assets')
                except (OSError, ValueError) as error:
                    errors.append(f'{path.name} 图源路径无效：{error}')
            for reference in re.findall(r'(?<!!)\[[^\[\]\n]*\]\(([^)]+)\)',body)+images:
                check_reference(reference,path.parent)
    for name in markers.keys() - LABS.keys():
        errors.append(f'未知播放器标记 {name}')
    for name in LABS:
        if markers[name] != 1:
            errors.append(f'{name} 需要一个对应的正文入口')
    for image in all_images:
        try:
            image_dimensions(DIST/'assets'/image)
        except (OSError,ValueError,ET.ParseError) as error:
            errors.append(f'图源无效：{image}：{error}')
    for path in list(DIST.glob('*.html'))+list((DIST/'assets').glob('*.svg')):
        if re.search(r'\bv\d+\.\d+(?:\.\d+)?|\b[0-9a-f]{40}\b',path.read_text(encoding='utf-8')):
            errors.append(f'{path.name} 仍展示具体产品版本或提交号')

    bundle_path = DIST/'technical-wiki-source.zip'
    if not bundle_path.is_file():
        errors.append('缺少图文源包')
    else:
        with zipfile.ZipFile(bundle_path) as bundle:
            if bundle.testzip():
                errors.append('图文源包校验失败')
            for name, expected in manuscripts.items():
                if name not in bundle.namelist():
                    errors.append(f'源包缺少 {name}')
                    continue
                check_download(bundle.read(name).decode('utf-8'), name, name)
                refs = re.findall(r'!\[[^\]]*\]\(([^)]+)\)',bundle.read(name).decode('utf-8'))
                if {Path(ref).name for ref in refs} != expected:
                    errors.append(f'源包 {name} 图源不一致')
                for reference in refs:
                    if reference != f'figures/{Path(reference).name}' or reference not in bundle.namelist():
                        errors.append(f'源包图源缺失 {reference}')
                    elif ((DIST/'assets'/Path(reference).name).is_file()
                          and bundle.read(reference) != (DIST/'assets'/Path(reference).name).read_bytes()):
                        errors.append(f'源包图源与网页不一致 {reference}')
                for reference in re.findall(r'(?<!!)\[[^\[\]\n]*\]\(([^)]+)\)',bundle.read(name).decode('utf-8')):
                    parsed = urlsplit(reference)
                    if not parsed.scheme and not parsed.netloc and parsed.path:
                        if parsed.path not in bundle.namelist() or '..' in Path(parsed.path).parts or parsed.path.startswith('/'):
                            errors.append(f'源包本地链接缺失或不可移植 {reference}')
            try:
                manifest = source_manifest(DIST / 'assets')
                if manifest is not None:
                    reference = f'figures/{SOURCE_MANIFEST}'
                    if reference not in bundle.namelist():
                        errors.append(f'源包缺少素材来源清单 {reference}')
                    elif bundle.read(reference) != manifest.read_bytes():
                        errors.append(f'源包素材来源清单与网页不一致 {reference}')
            except (OSError, ValueError) as error:
                errors.append(str(error))
    if errors:
        print('\n'.join('错误：'+error for error in errors),file=sys.stderr)
        return 1
    print(f'检查通过：{len(pages)} 篇网页、{len(DOWNLOADS)} 篇 Markdown、{len(all_images)} 张图源，{len(markers)} 个播放器的网页与下载入口一致，跨页锚点及 DOM 引用有效。')
    return 0


if __name__ == '__main__':
    sys.exit(main())

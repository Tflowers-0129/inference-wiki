"""Regenerate figures from the released event windows. No raw traces needed."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parents[1] / "dist/assets"
DATA = json.loads((ROOT/"events.json").read_text())
INK, MUTED, GRID = "#192f4d", "#465d79", "#d9e4f0"
BLUE, GREEN, TEAL, ORANGE, VIOLET, HOST, GRAY = (
    "#275ec8", "#008369", "#0d889c", "#cf5c16", "#7242bb", "#dce7fb", "#768da8")


class Figure:
    def __init__(self, h, title, context):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(context)}</desc>',
            '<style>text{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>',
            '<defs><marker id="arrow" refX="7" refY="4" orient="auto" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8"><path d="M0 0L8 4L0 8Z" fill="#526d98"/></marker></defs>']
        self.rect(0, 0, 1080, h, "#f4f8fd")
        self.text(28, 40, title, 27, INK, 700)
        self.text(28, 73, context, 18, MUTED)

    def rect(self, x, y, w, h, color, radius=0, title=""):
        self.svg.append(f'<rect x="{x:.5f}" y="{y}" width="{w:.6f}" height="{h}" rx="{radius}" fill="{color}">'
                        + (f'<title>{escape(title)}</title>' if title else "") + "</rect>")

    def line(self, x1, y1, x2, y2, color=GRID, arrow=False):
        extra = ' marker-end="url(#arrow)" stroke-width="1.6"' if arrow else ''
        self.svg.append(f'<line x1="{x1:.3f}" y1="{y1}" x2="{x2:.3f}" y2="{y2}" stroke="{color}"{extra}/>')

    def text(self, x, y, value, size=16, color=INK, weight=400, anchor="start"):
        self.svg.append(f'<text x="{x:.3f}" y="{y}" fill="{color}" xml:space="preserve" font-size="{size}" '
                        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def key(self, x, y, color, value):
        self.rect(x, y-13, 16, 14, color, 3)
        self.text(x+23, y, value, 17)

    def save(self, filename):
        (OUT/filename).write_text("\n".join(self.svg+["</svg>", ""]), encoding="utf-8")


def color(row):
    if row["lane"] == "Host":
        return HOST
    if "WAIT" in row["name"]:
        return ORANGE
    if "RECORD" in row["name"]:
        return GRAY
    if row["lane"] == "27" or "count" in row:
        return GREEN
    if row["name"] in ("MEMCPY_ASYNC", "SDMA_SQE", "UBDMA") or row.get("op") == "TensorMove":
        return TEAL
    if row["name"] == "FusedInferAttentionScore":
        return VIOLET
    return BLUE


def prefix():
    f = Figure(1342, "前缀命中后，第一层的两次 AllReduce 还在吗？",
               "Qwen3-8B  ·  A5 双卡 TP2  ·  同一条 257 token 请求的首轮  ·  每行按实测起止时间绘制")
    for x, c, label in [(28,HOST,"Host 调用"), (184,BLUE,"计算与写 KV"), (358,VIOLET,"注意力 FIA"),
                        (518,GREEN,"通信"), (633,TEAL,"拷贝 / DMA"), (800,ORANGE,"WAIT"), (922,GRAY,"RECORD")]:
        f.key(x, 108, c, label)
    tracks = ["Host", "61", "27", "55", "39", "40", "Group group_name_3 Communication"]
    labels = ["Host 选段", "流 61", "流 27", "流 55", "流 39", "流 40", "TP 汇总"]
    names = {"vllm::npu_rotary_embedding":"RoPE", "vllm::unified_attention_with_output":"Attention",
             "vllm::all_reduce":"归约"}
    scale = 0.68
    def x(t):
        return 147 + t*scale
    for i, (arm, rank) in enumerate([("miss",0), ("miss",1), ("hit",0), ("hit",1)]):
        first = DATA["service"][f"{arm}_rank{rank}"]["layer0"]
        rows = first["events"]
        assert set(r["lane"] for r in rows) == set(tracks)
        top = 129 + 280*i
        accent = BLUE if arm == "miss" else GREEN
        f.rect(18, top, 1044, 268, "white", 12)
        f.rect(18, top+13, 5, 25, accent, 2)
        f.text(35, top+31, ("未命中  ·  257 行" if arm=="miss" else "命中 256  ·  1 行")+f"     rank {rank}", 20, accent, 650)
        ar = [r["us"] for r in rows if "count" in r]
        fia, = [r for r in rows if r["name"]=="FusedInferAttentionScore"]
        f.text(1035, top+30, f'FIA  {fia["csv_us"]:.3f} μs       输出归约  {ar[0]:.3f} μs       down 归约  {ar[1]:.3f} μs', 17, MUTED, 550, "end")
        for j, name in enumerate(labels):
            f.text(35, top+86+26*j, name, 17, MUTED)
            f.rect(x(0), top+71+26*j, x(1300)-x(0), 17, "#f1f5fa")
        f.text(35, top+58, "本地 μs", 16, MUTED)
        for tick in [0,200,400,600,800,1000,1200,1300]:
            f.line(x(tick),top+65,x(tick),top+248)
            f.text(x(tick),top+58,tick,16,MUTED,400,"middle")
        for row in rows:
            yy = top+71+tracks.index(row["lane"])*26
            w = row["us"]*scale
            start = x(row["start"])
            hint = f'{row["name"]}  +{row["start"]} μs  ·  {row["us"]} μs'
            f.rect(start, yy, w, 17, color(row), title=hint)
            if row["lane"] == "Host":
                f.text(start+w/2, yy+14, names[row["name"]], 15, INK, 500, "middle")
        # Only a verified torch_to_npu edge. No interpolation between ranks.
        f.line(x(fia["flow_start"]), top+88, x(fia["start"]), top+96, "#526d98", True)
        # Leave the short copies just after FIA visible in all four windows.
        f.text(x(fia["start"])+33, top+111, "FIA", 15, VIOLET, 650)
        f.line(x(first["next_norm_us"]), top+96, x(first["next_norm_us"]), top+116, INK)
    f.text(28, 1271, "各面板从本 rank 的首个 RmsNorm 起算，流 61 的黑线标出下一次层首归一化。跨卡时钟未校准。", 17, INK)
    f.text(28, 1299, "箭头来自本地 torch_to_npu。TP 汇总与设备任务可能重叠，不能相加。短事件按比例保留，放大可查看。", 17, MUTED)
    f.text(28, 1326, "空白没有归因。WAIT 只表示记录到的同步任务。数据来自独立采样，各条件各一条请求。", 17, MUTED)
    f.save("a5-prefix-tp2.svg")


def projection():
    f = Figure(776, "同一份 INT8 权重，哪一步把输入变成整数？",
               "Qwen3-30B-A3B  ·  第 0 层 o_proj  ·  A5 单卡  ·  静态 W8A8  ·  四组各取第 3 个采样步")
    for x, c, name in [(28,HOST,"Host 算子"), (205,TEAL,"AscendQuantV2"), (435,BLUE,"QuantBatchMatmulV3")]:
        f.key(x,106,c,name)
    f.text(1038,106,"箭头为 torch_to_npu",17,MUTED,400,"end")
    def x(t):
        return 160+8.5*t
    for i,(m,dtype) in enumerate([(1,"bf16"),(1,"int8"),(32,"bf16"),(32,"int8")]):
        step = DATA["projection"][f"proj_{m}_{dtype}"]["steps"][2]
        yy = 127+141*i
        f.rect(18,yy,1044,130,"white",12)
        f.text(34,yy+28,f"{m} 行  ·  {dtype.upper()} 输入",19,INK,650)
        info = "      ".join(f'{k["op"]}   {k["us"]:.3f} μs' for k in step["kernels"])
        f.text(1030,yy+28,info,17,MUTED,550,"end")
        for j,title in enumerate(["Host", "流 61"]):
            f.text(35,yy+59+39*j,title,17,MUTED)
            f.rect(x(0),yy+42+j*39,850,21,"#f1f5fa")
        for t in range(0,101,20):
            f.line(x(t),yy+38,x(t),yy+105)
            f.text(x(t),yy+122,f"{t} μs" if t==100 else t,15,MUTED,400,"middle")
        for h in step["host"]:
            f.rect(x(h["start"]),yy+42,8.5*h["us"],21,HOST,2,h["name"])
            name = "vllm::quantize" if "quantize" in h["name"] else "npu_quant_matmul"
            f.text(x(h["start"]+h["us"]/2),yy+58,name,16,INK,500,"middle")
        for k in step["kernels"]:
            f.rect(x(k["start"]),yy+81,8.5*k["us"],21,BLUE if "Matmul" in k["op"] else TEAL,1,k["op"])
            f.line(x(k["flow_start"]),yy+63,x(k["start"]),yy+81,"#526d98",True)
    f.text(28,719,"各面板从本步的 Host 标记独立起算。输入为 INT8 时，整数已在测量范围外备好。",18,INK)
    f.text(28,749,"条宽是这一步的实测时长。空白尚未归因，单步截图不能代替关闭 profiler 后的重复计时。",17,MUTED)
    f.save("a5-projection-w8a8.svg")


def permits():
    waves = [json.loads(line) for line in (ROOT/"permits.jsonl").read_text().splitlines()]
    f = Figure(830, "C 到了以后，多少时间花在等发送？",
               "同一服务  ·  A、B、C 目标到达间隔 20 ms  ·  每档第 1 组计时样本  ·  profiler 关闭")
    for x0,c,title in [(28,ORANGE,"到达至发出"),(222,BLUE,"发出至首字"),(417,GREEN,"首字至流结束")]:
        f.key(x0,107,c,title)
    f.text(1038,107,"圆点为 5 个非空文本增量",17,MUTED,400,"end")
    def x(ns):
        return 114 + ns*1.8e-6
    for limit in [1,2,3]:
        wave, = [w for w in waves if w["limit"]==limit and w["phase"]=="timed" and w["rep"]==0]
        top = 129 + (limit-1)*206
        f.rect(18,top,1044,194,"white",12)
        f.text(36,top+32,f"客户端最多同时发 {limit} 条",20,INK,650)
        c = wave["group"][2]
        first = c["events"][0]["ns"]
        parts = [(c["sent"]-c["ready"])/1e6,(first-c["sent"])/1e6,(first-c["ready"])/1e6]
        f.text(1038,top+32, f"C   等发送 {parts[0]:.2f} ms     发出后 {parts[1]:.2f} ms     首字共等 {parts[2]:.2f} ms", 17,MUTED,550,"end")
        for i in range(0,501,100):
            f.line(x(i*1e6),top+44,x(i*1e6),top+163)
            f.text(x(i*1e6),top+183,str(i) if i<500 else "500 ms",16,MUTED,400,"middle")
        for j,r in enumerate(wave["group"]):
            y = top+57+39*j
            f.text(47,y+16,r["request"],19,INK,650)
            f.rect(x(0),y,900,20,"#f2f6fb")
            t = [r["ready"],r["sent"],r["events"][0]["ns"],r["done"]]
            for a,b,c in zip(t,t[1:],[ORANGE,BLUE,GREEN]):
                f.rect(x(a),y,x(b)-x(a),20,c)
            for e in r["events"]:
                f.svg.append(f'<circle cx="{x(e["ns"]):.3f}" cy="{y+10}" r="4.5" fill="white" stroke="{INK}" stroke-width="1.7"/>')
    f.text(28,771,"三幅图分别从本组客户端计时开始，按实际到达时刻绘制。每条请求都命中 256 个 token，再生成 5 个。",17,INK)
    f.text(28,802,"计时包括客户端线程调度与本机 HTTP。流结束取读到 [DONE] 的时刻。这里展示单组经过，统计表另列 12 组中位数。",16,MUTED)
    f.save("a5-client-permits.svg")


if __name__ == "__main__":
    prefix()
    projection()
    permits()

from common import Path, sys, read

p = Path(sys.argv[1])
text = Path("analysis.md").read_text()
for name, title in [
    ("full", "完整区间"),
    ("matched", "前 235 步"),
    ("sensitivity", "分方法比较"),
    ("delta", "稳定系数消融"),
    ("relative", "相对仅一阶矩"),
]:
    text += f"\n### {title}\n\n[![{title}](figures/{name}.png)](figures/{name}.svg)\n"


def row(items):
    return "|" + "|".join(map(str, items)) + "|\n"


for name, title in [
    ("final_step", "固定终点 705"),
    ("matched_length", "固定长度 235"),
    ("lengths", "不同局部长度"),
    ("absolute_energy", "绝对累计响应平方范数均值"),
    ("checkpoints", "配对 95% 置信区间"),
]:
    a = read(p, name)
    if name == "checkpoints":
        a = a[
            [
                "start",
                "length",
                "method",
                "ratio",
                "low",
                "high",
                "relative",
                "relative_low",
                "relative_high",
            ]
        ]
    text += f"\n## [{title}]({name}.csv)\n\n"
    text += row(a.columns) + row(["---"] * len(a.columns))
    for values in a.itertuples(index=False, name=None):
        text += row(
            (
                f"{x:.12g}"
                if name == "absolute_energy" and isinstance(x, float)
                else f"{x:.10f}" if isinstance(x, float) else x
            )
            for x in values
        )
(p / "README.md").write_text(text)

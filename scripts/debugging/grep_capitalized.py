import re, html
p = "data/raw/1318605/000095017022000796/tsla-20211231.htm"
t = html.unescape(re.sub(r"<[^>]+>", " ", open(p, encoding="utf8").read()))
t = re.sub(r"\s+", " ", t)
for m in re.finditer(r"capitali[sz]", t, re.I):
    ctx = t[max(0, m.start() - 200): m.end() + 200]
    if "interest" in ctx.lower():
        print(ctx, "\n---")
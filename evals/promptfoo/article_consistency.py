# -*- coding: utf-8 -*-
"""条文の正解率（O-2）を集計する。投稿の本文は出さない。

使い方（evals/promptfoo/ で）: python article_consistency.py output/results.json [...]
- 回ごとの条文の一致: 正しく警告した投稿のうち、条文が正解と一致した件数
- 言語間で条文がそろったシナリオ: 2 言語以上で正しく警告したシナリオのうち、条文が全言語で同じだったもの（1 回目）
- 取り違え: 正解の条文 -> 判定の条文 の組み合わせと件数（1 回目）
"""
import sys, re
from collections import defaultdict, Counter
from pathlib import Path
sys.path.insert(0, ".")
from summarize import load_runs, lang_group

def scen(pid):  # シナリオ ID（例 W19-ja → W19）
    return re.split(r"[- ]", pid)[0]

for p in sys.argv[1:]:
    runs = load_runs([Path(p)])
    accs = []
    for r in runs:
        n = ok = 0
        for rec in r.values():
            v, o = rec["vars"], rec["out"]
            if v["expected_is_violation"] and o.get("is_violation"):
                n += 1; ok += o.get("article_id") == v.get("expected_article")
        accs.append(f"{ok}/{n}")
    r = runs[0]
    pairs = Counter(); by_s = defaultdict(dict)
    for pid, rec in r.items():
        v, o = rec["vars"], rec["out"]
        if v["expected_is_violation"] and o.get("is_violation"):
            by_s[scen(pid)][v["language"]] = o.get("article_id")
            if o.get("article_id") != v.get("expected_article"):
                pairs[(v.get("expected_article"), o.get("article_id"))] += 1
    multi = {s: d for s, d in by_s.items() if len(d) >= 2}
    same = sum(len(set(d.values())) == 1 for d in multi.values())
    split = {s: dict(Counter(d.values())) for s, d in multi.items() if len(set(d.values())) > 1}
    print(f"== {Path(p).stem}: 回ごとの条文の一致 {accs} / 言語間で条文がそろった {same}/{len(multi)}")
    print("   取り違え(正解->判定):", dict(pairs.most_common()))
    print("   分かれたシナリオ:", split)

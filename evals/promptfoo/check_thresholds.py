# -*- coding: utf-8 -*-
"""promptfoo の結果を基準（thresholds.json）と比べ、精度が下がっていたら終了コード 1 を返す。

評価の CI（.github/workflows/eval.yml）で、プロンプトや判定の処理を変えたときに精度の低下に気づくために使う。
見逃しを最も重視するので、取りこぼしの件数・再現率（全体と言語別）・判定の失敗を見る。

使い方: python check_thresholds.py output/results.json [--thresholds thresholds.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

DEFAULT_THRESHOLDS = Path(__file__).resolve().parent / "thresholds.json"


def _results(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    res = data["results"]
    return res["results"] if isinstance(res, dict) else res


def compute(path: str) -> dict:
    """1 回目の判定（同じ id の最初の結果）で、全体と言語別の指標を数える"""
    seen: set[str] = set()
    total = collections.Counter()
    by_lang: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in _results(path):
        v = r["vars"]
        if v["id"] in seen:
            continue
        seen.add(v["id"])
        out = (r.get("response") or {}).get("output") or {}
        expected = bool(v["expected_is_violation"])
        for c in (total, by_lang[v["language"]]):
            if out.get("error"):
                c["errors"] += 1
                if expected:
                    c["positives"] += 1
                continue
            pred = bool(out.get("is_violation"))
            if expected:
                c["positives"] += 1
                c["misses" if not pred else "tp"] += 1
            elif pred:
                c["false_positives"] += 1

    def recall(c: collections.Counter) -> float:
        # 判定の失敗は取りこぼしに数える（最悪の値で比べる）
        return c["tp"] / c["positives"] if c["positives"] else 1.0

    return {
        "posts": len(seen),
        "misses": total["misses"],
        "false_positives": total["false_positives"],
        "errors": total["errors"],
        "recall": round(recall(total), 3),
        "recall_by_language": {lang: round(recall(c), 3) for lang, c in sorted(by_lang.items())},
    }


def check(metrics: dict, th: dict) -> list[str]:
    problems = []
    if metrics["misses"] > th["max_misses"]:
        problems.append(f"取りこぼし {metrics['misses']} 件 > 基準 {th['max_misses']} 件")
    if metrics["errors"] > th["max_errors"]:
        problems.append(f"判定の失敗 {metrics['errors']} 件 > 基準 {th['max_errors']} 件")
    if metrics["recall"] < th["min_recall"]:
        problems.append(f"再現率 {metrics['recall']} < 基準 {th['min_recall']}")
    for lang, val in metrics["recall_by_language"].items():
        floor = th.get("min_recall_by_language", {}).get(lang)
        if floor is not None and val < floor:
            problems.append(f"再現率（{lang}）{val} < 基準 {floor}")
    if metrics["false_positives"] > th["max_false_positives"]:
        problems.append(f"誤検知 {metrics['false_positives']} 件 > 基準 {th['max_false_positives']} 件")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    args = ap.parse_args()
    th = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    metrics = compute(args.results)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    problems = check(metrics, th)
    if problems:
        print("[NG] 基準を満たしていません:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("[OK] 基準を満たしています")
    return 0


if __name__ == "__main__":
    sys.exit(main())

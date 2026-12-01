# -*- coding: utf-8 -*-
"""評価用データセットを、シナリオ単位で開発用（dev）と確認用（test）に分ける。

過学習を避けるため、判定方式の改善は dev だけを見て行い、test は最後に一度だけ測る。
同じシナリオの 6 言語の対訳が dev と test にまたがらないよう、シナリオ単位で分ける。
警告すべきシナリオと警告しないシナリオの比率がそろうよう、正解ごとに分ける（層化）。

使い方（evals/promptfoo で）:
  python split.py make datasets/testcases.yaml   # split.json を作る（シード固定。作り直しても同じ結果）
  python split.py pattern dev                    # promptfoo の --filter-pattern に渡す正規表現を出す

split.json にはシナリオ ID だけを書く（投稿の本文は含めないので commit してよい）。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import yaml

SPLIT_PATH = Path(__file__).resolve().parent / "split.json"
SEED = 20261201
TEST_RATIO = 0.3


def make(testcases_path: str) -> dict:
    cases = yaml.safe_load(Path(testcases_path).read_text(encoding="utf-8"))
    label_by_scenario: dict[str, bool] = {}
    for c in cases:
        v = c["vars"]
        label_by_scenario.setdefault(v["scenario_id"], bool(v["expected_is_violation"]))

    rng = random.Random(SEED)
    split = {"seed": SEED, "test_ratio": TEST_RATIO, "dev": [], "test": []}
    for label in (True, False):
        scenarios = sorted(s for s, lab in label_by_scenario.items() if lab is label)
        rng.shuffle(scenarios)
        n_test = round(len(scenarios) * TEST_RATIO)
        split["test"].extend(sorted(scenarios[:n_test]))
        split["dev"].extend(sorted(scenarios[n_test:]))
    split["dev"].sort()
    split["test"].sort()
    SPLIT_PATH.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return split


def pattern(part: str) -> str:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    ids = "|".join(split[part])
    # description は「W01-ja [違反] ...」か、言語混在なら「X01 [違反] ...」の形
    return f"^({ids})[- ]"


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "make":
        s = make(sys.argv[2])
        print(f"[OK] dev {len(s['dev'])} シナリオ / test {len(s['test'])} シナリオ -> {SPLIT_PATH.name}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "pattern" and sys.argv[2] in ("dev", "test"):
        print(pattern(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(1)

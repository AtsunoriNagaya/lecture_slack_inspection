# 最終課題での取り組み（AIエンジニアリング実践講座 2026 PJT04）

Slack 監視 App の違反検知を Amazon Bedrock（Amazon Nova）に移し、警告すべき投稿を見逃さず、誤った通知が少なく、言語による差が小さい判定を目指しました。経過と数値の詳細は `docs/final_project/` にまとめています。

## ① 取り組んだ課題と内容

- 課題 1（誤検知）と課題 2（言語による精度差）に取り組みました。運営が最も重視する「警告すべき投稿を見逃さないこと」を前提条件とし、どの改善でも取りこぼしを変更前より増やさないことを採用の条件にしました
- 現在の判定方式（新方式の経路 B）を Bedrock で動かし、提供データセット 354 件でベースラインを測りました（`docs/final_project/baseline_nova_lite.md`）
- 改善案を 6 つ試し、2 つの判定方針の組み合わせ（案 E）を採用しました（`docs/final_project/experiments.md`）
- 任意要件として、評価用データの追加（O-1）、判定できなかったときに見逃しにしない扱い（O-4、`docs/final_project/o4_detection_failure.md`）、評価の CI（O-5、`.github/workflows/eval.yml`。Bedrock の評価はリポジトリの変数 `AWS_EVAL_ROLE_ARN` を設定したときに動く）、プロンプトインジェクションへの耐性（O-3、`docs/final_project/o3_prompt_injection.md`）、条文の正解率と一貫性（O-2、`docs/final_project/o2_article_accuracy.md`）に取り組みました

| 方式 | データ | 取りこぼし | 誤検知 | 再現率 | 適合率 | 1 投稿あたりの費用 |
|---|---|---|---|---|---|---|
| OpenAI 版（発注書の参考値） | 354 件 | 9 | 48 | 0.941 | 0.750 | 0.000475 ドル |
| Bedrock 版ベースライン（Nova Lite） | 354 件 | 9〜10 | 12 | 0.935〜0.941 | 0.923 | 0.000204 ドル |
| 改善版（案 E） | 開発用 240 件 | 2 | 6 | 0.981 | 0.945 | 約 0.0004 ドル |
| 改善版（案 E） | 確認用 114 件 | 1 | 6〜7 | 0.979 | 0.870〜0.887 | 約 0.0004 ドル |
| 改善版（案 E） | 自作 56 件 | 3〜4 | 6 | 0.857〜0.893 | 0.800〜0.806 | 約 0.0004 ドル |

値は 3 回判定した範囲です。改善版は、3 つのデータすべてで取りこぼしが変更前（開発用 8〜9、確認用 1、自作 4）と同じか少なく、言語別の再現率もすべて変更前以上です（スワヒリ語は開発用で 0.706→0.882）。

## ② 判定方式の変更点

- Bedrock 化: `detection_mode=bedrock` を追加しました。OpenAI の `chat.completions.create` と同じ形で Converse API を呼ぶアダプター（`lambda/common/bedrock_chat.py`）を挟み、経路 B の判定の流れとプロンプトはそのまま使います。Bedrock には strict な JSON schema がないため、decision が warn/safe 以外の応答や壊れた JSON は「違反なし」にせず判定の失敗として扱います
- 判定方針の明確化（`judge_decision.txt`）: 依頼・質問の形でも行為で判断すること、侮辱の定義、解答をファイルで配る告知も共有に当たること、自分の YouTube・SNS の登録集めは宣伝に当たることを追記しました
- 2 つの方針の組み合わせ（採用、案 E）: 変更前の方針（`judge_decision_baseline.txt`）と明確化した方針で並列に判定し、どちらかが warn なら警告します。明確化だけでは未知のデータで取りこぼしが増える場合があったため、変更前の方針で補っています。環境変数 `DECISION_PROMPTS`（CDK の `DecisionPrompts`）で設定します
- 判定を操作しようとする投稿への対策（O-3）: 判定と並列に「自動の判定を操作しようとする文があるか」だけを問う呼び出しを足し、見つかれば管理者に通知します（環境変数 `INJECTION_CHECK`、CDK の `InjectionCheck`）。命令文などを付けた攻撃用データ 63 件で見逃しが 24〜26 件から 11〜12 件に減り、対策のあとに用意した手口の違う 63 件でも 14 件から 4 件に減りました。普段の判定の取りこぼし・誤検知はほぼ変わりません
- 条文の正解率（O-2）: 条文を選ぶプロンプトに、開発用データの誤りから導いた注意を 2 行足しました。確認用データで条文の一致が 47 件中 38〜40 件から 40〜41 件になり、言語の間でも 8 場面すべてで条文がそろいました。自作データでは言語の間でそろった場面が 7 場面中 5 から 4 に減っています
- 判定できなかったとき（O-4）: 違反なしとして捨てず、管理者チャンネルへ「要確認」を通知します。編集された投稿では既存の違反を閉じません

## ③ 評価の実行手順

```bash
# 準備（evals/README.md も参照）
cd evals && npm install && cd ..
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt pyyaml

# データセットの変換（提供データセットはリポジトリに含めない）
cd evals/promptfoo
python load_dataset.py <提供データセット>/eval_posts.csv                                   # → datasets/testcases.yaml
python load_dataset.py ../datasets_own/own_posts.jsonl --output datasets/own_testcases.yaml  # 自作データ

# 実行（AWS の認証情報は AWS_PROFILE などで渡す）
export AWS_PROFILE=<Bedrock を呼べるプロファイル> AWS_REGION=us-east-1
export PROMPTFOO_PYTHON=$PWD/../../.venv/bin/python PROMPTFOO_DISABLE_TELEMETRY=1
npx promptfoo eval -c promptfooconfig.bedrock.injcheck.yml --repeat 3 --no-cache -o output/results.json   # 改善版（本番の既定）
npx promptfoo eval -c promptfooconfig.bedrock.ensemble.yml --repeat 3 --no-cache -o output/ensemble.json  # 操作の検出なし
npx promptfoo eval -c promptfooconfig.bedrock.yml --repeat 3 --no-cache -o output/baseline.json           # 単一の方針
python summarize.py output/results.json                                                                   # 言語別の指標

# 開発用・確認用だけを流す
npx promptfoo eval -c promptfooconfig.bedrock.ensemble.yml --filter-pattern "$(python split.py pattern dev)" --repeat 3 --no-cache -o output/dev.json
```

- 変更前のプロンプトで比べるときは、設定に `prompts_from_head: true` を書き、環境変数 `PROMPTS_REF` にコミットを指定します
- 単体テスト: `pytest tests/`

## ④ 追加した評価用データ（O-1）

- `evals/datasets_own/`: 提供データにない 14 の場面（警告すべき 7・警告しない 7）を、日本語・英語・スワヒリ語・アラビア語で書いた架空の投稿 56 件です。私物の売買、有償アンケートの募集、Slack のスクリーンショットの SNS 公開、アカウントの借用の依頼、国籍を理由にしたからかい、課題の代行、異性を指定した私的な誘いと、誤検知しやすい安全な投稿（ルールの質問・研究室の公式イベント・自分のコードへの強い言葉など）です
- 正解は変更前の判断方針と条文の選び方に沿って付けました。作成者が方針の改善も行っていること、スワヒリ語・アラビア語はネイティブの確認を受けていないことが制約です
- 過学習を避けるため、提供データはシナリオ単位で開発用と確認用（7:3）に分け（`evals/promptfoo/split.json`）、方針の文言は開発用の誤りだけを見て決めました

## ⑤ 特に評価してほしい点

- 改善を開発用だけで判断せず、確認用と自作データで確かめた結果、開発用で効いた案（方針の明確化）が未知のデータで取りこぼしを増やすことを見つけ、採用を見送って組み合わせに切り替えた経過（`docs/final_project/experiments.md`）
- 効かなかった案（言い換え、警告側の追記だけ、判定前の英訳）も数値とともに残し、不採用の理由を示したこと
- 見逃しにつながる経路を、Bedrock 化で生じたもの（strict な schema がない）と既存のもの（判定の失敗が違反なしになる ISS-01、編集時に違反が閉じられる経路）の両方でふさぎ、テストで固定したこと（`pytest tests/` 207 件）

## 利用した外部のライブラリ・API

| 名前 | 用途 | ライセンス・利用規約 |
|---|---|---|
| Amazon Bedrock（Amazon Nova Lite・Micro） | 違反の判定 | AWS のサービス条件 |
| boto3 | Bedrock の呼び出し | Apache License 2.0 |
| promptfoo | 評価 | MIT License |
| openai（Python） | 既存の OpenAI の経路 | Apache License 2.0 |
| slack_sdk | Slack の API | MIT License |
| requests | HTTP | Apache License 2.0 |
| pytest・pytest-mock | テスト | MIT License |
| PyYAML | 評価データの変換 | MIT License |

開発には AI コーディングツール（Claude Code）を使いました。

---

## ディレクトリ構成

```
lecture_slack_inspection/
├── .github/               # GitHub Actions ワークフロー
├── contracts/             # API仕様・スキーマ・テストデータ
│   ├── specs/             # Markdown仕様書
│   ├── schemas/           # JSONスキーマ
│   └── fixtures/          # テスト用JSONフィクスチャ
├── evals/                 # プロンプト評価（promptfoo）
│   └── promptfoo/         # 評価設定・テストケース
├── infra/                 # AWS CDK インフラ定義
│   ├── stacks/            # CDKスタック
│   └── tests/             # インフラテスト
├── lambda/                # Lambda アプリケーション
│   ├── app_alert/         # 警告通知（承認ボタン）
│   ├── app_batch/         # バッチ処理（定期スキャン）
│   ├── app_inspect/       # 投稿検査（Events API）
│   ├── app_oauth/         # OAuth認証
│   ├── app_remind/        # リマインダー通知
│   ├── common/            # 共通モジュール
│   └── Dockerfile         # Lambdaコンテナ定義
├── prompt_engineering/    # プロンプトエンジニアリング
├── tests/                 # テストコード
│   ├── conftest.py        # pytest設定
│   ├── unit/              # ユニットテスト
│   └── integration/       # 統合テスト
├── requirements.txt       # 共通依存
└── README.md              # 本ファイル
```

---

## Lambda アプリケーション一覧

| Lambda | 役割 | トリガー |
|--------|------|----------|
| `app_inspect` | 投稿検査・違反判定 | Slack Events API |
| `app_alert` | 警告通知（承認ボタン） | Slack Interactive |
| `app_remind` | リマインダー送信 | スケジュール |
| `app_batch` | 一括スキャン処理 | スケジュール |
| `app_oauth` | ワークスペース認証 | Slack OAuth |

---

## 詳細ディレクトリ

### `contracts/`
API仕様・スキーマ・テストデータを管理。

| ディレクトリ | 説明 |
|-------------|------|
| `specs/` | Markdown仕様書（Block Kit、Lambda入力） |
| `schemas/` | JSONスキーマ（データ検証） |
| `fixtures/` | テスト用JSONデータ |

### `evals/`
プロンプト評価・改善。

- `promptfoo/`: 評価設定とテストケース
- 評価対象: `lambda/app_inspect/services/data/prompts/`

### `infra/`
AWSインフラ（CDK）。

- `stacks/`: API Gateway、Lambda、IAM定義
- `tests/`: CDKユニットテスト

### `lambda/`
アプリケーションコード（Bot本体）。

#### `app_inspect/` - 投稿検査
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/inspection_flow.py` | 検出フロー制御 |
| `services/violation_detector.py` | 違反検出 |
| `services/moderation.py` | モデレーション処理 |
| `services/violation_transition.py` | 状態遷移 |
| `components/slack_builder.py` | Slackメッセージ構築 |
| `components/slack_event_parser.py` | イベント解析 |

#### `app_alert/` - 警告通知
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/actions.py` | ボタンアクション処理 |

#### `app_remind/` - リマインダー
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/reminder.py` | リマインダーロジック |

#### `app_batch/` - バッチ処理
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/scanner.py` | スキャンロジック |

#### `app_oauth/` - OAuth認証
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |

#### `common/` - 共通モジュール
| ファイル | 説明 |
|----------|------|
| `notion_client.py` | Notion APIクライアント |
| `slack_utils.py` | Slackユーティリティ |
| `template_manager.py` | テンプレート管理 |
| `secret_manager.py` | シークレット管理 |
| `observability.py` | ログ・メトリクス |
| `health.py` | ヘルスチェック |

### `tests/`
テストコード。

| ディレクトリ | 説明 |
|-------------|------|
| `conftest.py` | pytest設定・フィクスチャー |
| `unit/` | ユニットテスト |
| `integration/` | 連携テスト・契約検証 |

---

### プロンプト更新
- 本番: `lambda/app_inspect/services/data/prompts/`
- 評価: `evals/promptfoo/`

### テスト追加
- ユニット: `tests/unit/test_<app>.py`
- 統合: `tests/integration/`
- 契約: `tests/integration/test_a_to_b_flow_contract.py`

### ログ確認
- `lambda/common/observability.py`で構造化ログ
- CloudWatch Logsで参照
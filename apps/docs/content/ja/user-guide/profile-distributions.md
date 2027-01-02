---
sidebar_position: 3
---

# エージェント配布: エージェント一式を共有する [#profile-distributions-share-a-whole-agent]

**エージェント配布**は、`distribution.yaml` マニフェストを含むフォルダです。パーソナリティ、スキル、ルーチン、移植可能な設定を含めることができます。ローカルディレクトリまたはGitリポジトリからインストールします。インストールする人は、自分のアカウントと認証情報を用意します。

[エージェント](./profiles.md)が1台のマシン上にあるものだとすれば、配布はそのエージェントを共有可能にしたものです。直接共有することも、[エージェントマーケットプレイス](#agents-marketplace) に提出することもできます。

## エージェントを共有する2つの方法 [#two-ways-to-share-a-profile]

Hermesには2つの共有方法があり、それぞれ異なる問いに答えます。配布は永続的な方法で、エクスポートファイルは手軽な方法です。

| | **配布**（gitリポジトリ） | **エクスポートファイル**（`.tar.gz`） |
|---|---|---|
| 届け方 | `hermes profile install <repo>` | ファイルを送る — チャット、AirDrop、USB、メール |
| 受け取る人に必要なもの | git と、リポジトリへのアクセス | そのファイル |
| 更新 | `hermes profile update` が新しいバージョンを取り込む | ファイルを再送する |
| バージョニング | Gitからの直接インストールはデフォルトブランチを追跡。Marketの掲載はレビュー済みコミットに固定 | なし — ある時点のスナップショット |
| 作者のセットアップコスト | `distribution.yaml` + `.gitignore` + リポジトリ | なし — コマンド1つ |
| 含まれるもの | 作成されたファイル、スキル、ルーチン、セットアップ要件 | 個人データやDesktopのレイアウトも含まれうるスナップショット |
| 作成方法 | `hermes profile install` / `update` | `/backup export` と `/backup import`、または `hermes profile export` / `import` |

エージェントが今後も改善し続けるプロダクトで、他の人が追従すべきものであれば **配布** を選びます: チームのレビュー済み社内エージェント、コミュニティ向けリリース、5台のマシンにデプロイする同じエージェントなどです。

今すぐ誰かに自分のセットアップを渡したいだけの場合や、新しいノートPCに移行する場合は **エクスポートファイル** を選びます。リポジトリもマニフェストも不要です — チャットで `/backup export` を実行してファイルを渡せば、相手は `/backup import` を実行します。[エージェントファイルのエクスポートとインポート](#export-and-import-a-profile-file) を参照してください。

この2つは排他的ではありません。多くの作者は、エージェントを自分で使い込み、同僚に `/backup export` で渡して意見をもらい、バージョン管理する価値が出てきたら配布として公開しています。

:::note[どちらもマーケットプレイスへの提出物ではありません]
エクスポートファイルはバックアップです。チャット、メモリ、`state.db`、`config.yaml` が含まれることがあるため、マーケットプレイスのチェックでは
拒否されます。Gitからインストールできる配布でも、`config.yaml` や `mcp.json` を同梱していることがあるため、拒否される場合があります。
エージェントを掲載するには、[エージェントの提出](../developer-guide/agent-catalog-submission.md) の説明に従ってクリーンなパッケージを作成してください。
:::

## これが意味すること

配布は、マニフェスト、`SOUL.md`、スキル1つだけという小さなものでも構いません。動作する例として、Hermesのソースチェックアウトのルートから [Palette Notes](https://github.com/NousResearch/hermes-agent/tree/main/apps/docs/agent-marketplace-example/palette-notes) を試してみてください。まずパッケージのファイルを読んでください。すでに使っているエージェントと試用を分けておけるよう、未使用のプロファイル名を使います。

```bash
hermes profile install ./apps/docs/agent-marketplace-example/palette-notes --name palette-trial
hermes profile info palette-trial
hermes -p palette-trial cron list --all
```

記録されたソースとバージョンを確認します。**Weekly palette review** は一時停止状態になっているはずです。これらの確認には、アカウント接続、モデル呼び出し、プラグインのいずれも不要です。設定済みのモデルで会話を試すには、`hermes -p palette-trial chat` を実行して、次のスターターを貼り付けます:

> Draft a note for #176B5D on a white Save button. We picked it to match our logo. Contrast is untested.

理由と未完了のチェックが書かれたデザインノートが返ることを確認してください。色がテストに合格したという主張が返るべきではありません。このエージェントは、ファイルを読まずに貼り付けたテキストを使えます。オプションのDesktopカラーピッカーは省略でき、ルーチンは一時停止のままで構いません。チャットとその後のルーチンの実行には設定済みのモデルが使われ、料金が発生する場合があります。

## エージェントマーケットプレイス [#agents-marketplace]

Hermes Marketで **Agents** を探してください。組み込みツールだけで完全に動作するエージェントもあれば、特定のタスクにプラグインを使うエージェントもあります。すぐに試せる部分と、セットアップが必要な部分を確認してください。

- **ソースをレビューする。** コミュニティの掲載では、リポジトリ、正確なコミット、パッケージのサブディレクトリを確認します。エージェントが何を読み、何を送信し、どのルーチンを含むかを確認してください。レビュー済みであることは、あなたのアカウントの使用、ヘルパーの実行、支払いを許可するものではありません。
- **何をセットアップするか決める。** 必須の依存関係は、中核となるタスクに必要なものです。断った場合、そのタスクの準備ができていると思わないでください。オプションの依存関係には代替手段があるはずです。Palette Notesでは、プラグインがまったくなくても色を貼り付けられます。インストール済みであることは、有効、接続済み、準備完了を意味しません。別のコピーだけでなく、このエージェントのセットアップを確認してください。組み込みツールは引き続きあなたの設定に従います。
- **まず1つの結果から始める。** 新しい会話でスターターを試してください。[ルーチン](./features/cron.md) を有効にする前に、入力、タイムゾーン、配信先を確認します。ローカルの実行履歴とInboxへの配信は別々の選択です。繰り返しに同意することは、今日の回答のコピーを送信することを意味しません。

上記のローカルCLIの例は、Marketの掲載ではなく配布をテストするものです。通常の `hermes profile install` はプラグインの権限を付与しません。オプションのプラグインは、インストールせずに記録します。配布がプラグインを必須としている場合、汎用インストーラーはレビューのために停止します。このチェックを通過するためだけに、インストールを強制したり、必須の依存関係をオプションに変更したりしないでください。

[スタンドアロンのプラグインパック](./features/plugins.md#plugin-packs) の場合、`hermes-pack.yaml` が記述するのはエージェントではなくプラグインのセットです。そのスキルIDは情報提供のためのものなので、エージェントには代わりに完全な `skills/` フォルダを同梱してください。

## なぜgitか？

Gitを使うと、読む人は正確なファイルをレビューし、バージョンを比較できます。Gitからの直接インストールには、Gitとリポジトリへのアクセスが必要です。この方法では、`distribution.yaml` をリポジトリのルートに置いてください。ローカルディレクトリの場合は、マニフェストを含むフォルダをCLIに指定します。そのディレクトリは今後の更新でもソースとして使われるため、利用できる状態を保ってください。

```bash
hermes profile install github.com/you/my-research-agent --alias
```

デフォルトブランチが変わると、`hermes profile update my-research-agent` はそれを読み直します。Gitのタグはリリースを記録するものであり、このコマンドのバージョンを固定するものではありません。

## どんなときに配布を使うべきか？

向いているケース:

- **特化したエージェントを共有する場合** — コンプライアンス監視、コードレビュアー、リサーチアシスタント、カスタマーサポートボットなど — をチームやコミュニティと共有するとき。
- **同じエージェントを複数のマシンにデプロイする場合**で、毎回手動でファイルをコピーしたくないとき。
- **エージェントを反復改善している場合**で、受け取る人に1つのコマンドで新しいバージョンを取り込んでもらいたいとき。
- **エージェントをプロダクトとして構築している場合** — こだわりのデフォルト、厳選したスキル、チューニングしたプロンプト — を、他の人が出発点として使うべきものとして提供するとき。

向いていないケース:

- **今すぐ一度だけ、誰かに自分のセットアップを渡したい場合。** 配布にはマニフェストと厳選されたファイル一式が必要です。`/backup export` にはそのどれも不要です — [エージェントファイルのエクスポートとインポート](#export-and-import-a-profile-file) を参照してください。エージェントのバックアップや新しいマシンへの移行も同様です。
- **デスクトップのテーマとレイアウトを共有したい場合。** 配布が運ぶのは、エージェントの作成されたファイルと要件です。デスクトップアプリから作成したエクスポートは、見た目も運びます: スキン、ライト/ダークモード、カスタムテーマ、レールの色、ウィンドウのレイアウトです。
- **エージェントと一緒にAPIキーを共有したい場合。** `auth.json`、`.env`、およびHermesがエージェントから読み取るその他の認証情報ストア（`.op.env`、`npmrc`、OAuthとボットトークンのファイル、`honcho.json`、`mem0.json`、`teams_pipeline_store.json`、`mcp-tokens/`、`vault/`、`proxy/`、ブラウザプロファイル、プラットフォームのセッション、そしてルートまたはスキル配下にネストされた `.ssh/`、`.aws/`、`.gnupg/`、`.kube/`、`.docker/`、`.azure/`、`.config/gh/`、`.config/gcloud/`、`.envrc`）は、配布から意図的に除外されています。インストールする人それぞれが自分の認証情報を持参します。（エクスポートファイルもこれらを取り除きます。）
- **メモリ / セッション / 会話履歴を共有したい場合。** それらはユーザーデータであり、配布のコンテンツではありません。決して同梱されません。（エクスポートファイルはここが異なります — 送る前に [エクスポートに含まれるもの](#what-an-export-file-contains) を読んでください。）

:::caution
**Hermesはgitを制御しません。** このページで説明するファイルの除外は、誰かが `hermes profile install` または `hermes profile update` を実行したときに **インストーラー** によって適用されます。`git add` や `git commit` を実行したときには **適用されません**。
:::

## ライフサイクル: 作者からインストール、そして更新まで

以下の手順は、配布の直接インストールを対象としています。追加のレビュー要件については、[コミュニティ: 公開エージェントを公開する](#community-publish-a-public-agent) を参照してください。

---

## 作者向け: 配布を公開する [#for-authors-publishing-a-distribution]

### ステップ1 — 動作するエージェントから始める [#step-1--start-from-a-working-profile]

他のエージェントと同じように、エージェントを構築・改善します:

```bash
hermes profile create research-bot
research-bot setup                    # configure model, API keys
# Edit ~/.hermes/profiles/research-bot/SOUL.md
# Install skills, wire up MCP servers, schedule cron jobs, etc.
research-bot chat                     # dogfood until it feels right
```

### ステップ2 — `distribution.yaml` を追加する

クリーンなリリースフォルダに `distribution.yaml` を書きます。共有するつもりのファイルだけをコピーしてください。例:

```yaml
name: research-bot
version: "1.0.0"
description: "Autonomous research assistant with arXiv and web tools"
hermes_requires: ">=0.12.0"
author: "Your Name"
license: "MIT"

# Tell installers which env vars the agent needs. These are checked against
# the installer's shell and existing .env file so they don't get nagged
# about keys they already have configured.
env_requires:
  - name: OPENAI_API_KEY
    description: "OpenAI API key (for model access)"
    required: true
  - name: SERPAPI_KEY
    description: "SerpAPI key for web search"
    required: false
```

基本的な直接インストールで必須なのは `name` だけです。`env_requires` はセットアップを説明するものなので、値そのものをマニフェストに書かないでください。Marketへの掲載には追加の要件があります。

### ステップ3 — 最初のコミットの前に `.gitignore` を作成する [#step-3--create-a-gitignore-before-the-first-commit]

:::warning
これは `git init` や `git add` を実行する **前に** 行ってください。すでにそのエージェントとチャットしたり、セットアップを実行したり、その他の方法で使用したりしている場合、プロファイルには同梱してはいけないファイルが含まれています: `.env`、`auth.json`、`memories/`、`sessions/`、`state.db*`、`logs/` などです。
:::

リリースフォルダに `.gitignore` を作成します。まず次の除外設定から始め、自分のファイルに合わせて調整してください:

```gitignore
# Credentials & secrets — NEVER commit
auth.json
.env
.env.EXAMPLE
.env.bak*

# Runtime databases & state
state.db
state.db-shm
state.db-wal
hermes_state.db
response_store.db
response_store.db-shm
response_store.db-wal
gateway.pid
gateway_state.json
processes.json
auth.lock
active_profile
.update_check

# User data — NEVER commit
memories/
sessions/
logs/
plans/
workspace/
home/

# Caches & generated artifacts
image_cache/
audio_cache/
document_cache/
browser_screenshots/
cache/

# Infrastructure (should not be in profile dir, but safe to exclude)
hermes-agent/
.worktrees/
profiles/
bin/
node_modules/

# User customization namespace — your local overrides
local/

# Checkpoints & backups (can be huge)
checkpoints/
sandboxes/
backups/

# Logs
errors.log
.hermes_history

# Distribution-authored scheduler/skills state only
cron/*
!cron/jobs.json
skills/.*
```

これは [インストーラーの除外対象](#whats-not-in-a-distribution-ever) の完全な写しではありません。スキルのリソースやプロンプトも含め、ステージした各ファイルをレビューしてください。すでにGitで追跡されているファイルから、`.gitignore` で認証情報を取り除くことはできません。

ルーチンについては、定義だけを含むクリーンな `cron/jobs.json` を作成します。稼働中のスケジューラーのストアをコミットしないでください。Hermesは `cron/` 配下のそれ以外のすべてのエントリをランタイム状態（ロック、台帳、出力、提案、将来のスケジューラーのサイドカー）として扱い、配布からインストールしたり置き換えたりすることはありません。`skills/` 直下の隠しエントリも同様にHermesのローカルな管理情報です。作成されたスキルディレクトリ内の隠しファイルは、そのスキルの一部として扱われます。

Market外での直接配布では、同梱するジョブは独自の `timezone` をピン留めでき（例えば、すべてのインストール先で同じ瞬間に届く、09:00 `America/New_York` の市況アップデート）、その他のジョブは各ユーザー自身のタイムゾーンに従います。[同梱エージェントにおけるピン留めジョブとローカル時刻のジョブ](./features/cron.md#pinned-and-local-time-jobs-in-a-shipped-profile) を参照してください。

### ステップ4 — gitリポジトリにプッシュする

```bash
# From a clean release folder, not your running profile:
git init -b main
git add .gitignore distribution.yaml SOUL.md skills/
# Stage any other reviewed files, such as cron/jobs.json, by name.
git diff --cached --stat
git diff --cached
git commit -m "v1.0.0"
git remote add origin git@github.com:you/research-bot.git
git tag v1.0.0
git push -u origin main --tags
```

これでリポジトリが配布になりました。アクセスできる人なら誰でもインストールできます。

:::note
インストーラーは、作者が何らかの理由で [ハード除外パス](#whats-not-in-a-distribution-ever) を同梱してしまった場合でも、それらをさらに取り除きます — ただし、それが守るのはインストールする人であり、作者ではありません。 
:::

### ステップ5 — バージョン付きリリースをタグ付けする

エージェントが安定したポイントに達するたびに、バージョンを上げてタグを付けます:

```bash
# Edit distribution.yaml: version: 1.1.0
git add distribution.yaml SOUL.md skills/
git commit -m "v1.1.0: tighter research SOUL, add arxiv skill"
git tag v1.1.0
git push origin main --tags
```

Gitからの直接更新が読み取るのは、最新のタグではなくデフォルトブランチです。タグを変更しても、レビュー済みのMarketの掲載は更新されません。

### リポジトリの見た目

典型的なリリースフォルダには、次のものが含まれます:

```text
research-bot/
  .gitignore
  distribution.yaml
  SOUL.md
  config.yaml                 # optional, portable defaults only
  mcp.json                    # optional, no credentials
  skills/arxiv-search/SKILL.md
  skills/arxiv-search/templates/brief.md
  cron/jobs.json              # optional, new routines arrive paused
  README.md
```

`config.yaml` と `mcp.json` は直接インストール専用です。マーケットプレイスのパッケージには、どちらも含めてはいけません。代わりに `distribution.yaml` でMCPサーバーを指定します。[エージェントの提出](../developer-guide/agent-catalog-submission.md#setup-what-the-agent-needs) を参照してください。

### 配布所有 vs ユーザー所有

ディレクトリまたはGitから直接インストールする汎用の配布では、作者が範囲を絞らない限り、同梱されたペイロード全体が管理対象だと考えてください。特に、同梱されたスキルディレクトリの **内部** に加えた編集は置き換えられることがあります。主な例は次のとおりです:

| カテゴリ | パス | 更新時 |
|---|---|---|
| **配布所有** | `SOUL.md`、`mcp.json`、`skills/`、`cron/jobs.json`、`distribution.yaml` | ファイルは新しいクローンから置き換えられます。スキルディレクトリはエントリごとにマージされます。`cron/jobs.json` はジョブidごとにマージされます: 同梱された定義はその場で更新され、あなたのローカルのジョブと各ジョブの一時停止/有効の状態は残り、新たに同梱されたジョブは一時停止状態で届きます。その他の `cron/` のファイルと `skills/` 直下の隠しメタデータはランタイム状態であり、ローカルに残ります。 |
| **設定オーバーライド** | `config.yaml` | モデルやプロバイダーの選択も含め、デフォルトで保持されます。更新時に `--force-config` を渡すとリセットされます。 |
| **ユーザー所有** | `memories/`、`sessions/`、`state.db*`、`auth.json`、`.env` とその他の認証情報ストア（`platforms/pairing/` や `platforms/whatsapp/session/` のように配布所有ディレクトリの配下にあるものを含む）と、Hermesがそれらについて保持する復旧用のコピー（`state-snapshots/`、`auth.json.corrupt`、`.env.bak-*`）、`logs/`、`workspace/`、`plans/`、`home/`、`*_cache/`、`local/` | 一切手を触れません。また、`distribution_owned` で認証情報ストアを所有対象にすることはできません。あなたのエージェントで認証情報ストアを含むディレクトリがある場所にファイルを同梱する更新（`platforms` という名前のファイルなど）は、何かが書き込まれる前に拒否されます |

汎用の配布では、マニフェストで配布所有のリストを絞り込めます。これはMarketの掲載用フィールドではありません:

```yaml
distribution_owned:
  - SOUL.md
  - skills/research/            # only my research skills; other installed skills stay
  - cron/jobs.json              # canonical cron store; merged job by job
```

リストがない場合、その他の同梱ファイルもコピーされることがあります。個人の作業は、スキルの `templates/` フォルダではなく、`local/` またはパッケージの外に置いてください。

---

## インストールする人向け: 配布を使う

### インストール

```bash
hermes profile install github.com/you/research-bot --alias
```

何が起こるか:

1. Gitの浅いクローンをステージングするか、ローカルディレクトリをその場で読み取ります。
2. `distribution.yaml` を読み取り、マニフェスト（名前、バージョン、説明、作者、必要な環境変数）を表示します。
3. 必要な各環境変数を、あなたのシェル環境と対象エージェントの既存の `.env` に対してチェックします。それぞれを `✓ set` または `needs setting` とマークするので、何を設定すべきか正確に分かります。
4. 確認を求めます。`-y` / `--yes` を渡すとスキップできます。
5. 配布所有のファイルを `~/.hermes/profiles/research-bot/`（またはマニフェストの `name` が解決される場所）にコピーします。[ハード除外パス](#whats-not-in-a-distribution-ever) は、作者が誤ってリポジトリに残していた場合でも、このコピーの際に取り除かれます。
6. 配布が環境の要件を宣言している場合やテンプレートを提供している場合は、`.env.EXAMPLE` でセットアップ手順を確認してください。値は非公開にしておきます。
7. `--alias` を付けると、`research-bot chat` を直接実行できるようにラッパーを作成します。

### ソースの種類

直接インストールでは、ルートにマニフェストがあるリポジトリ、またはローカルのパッケージディレクトリを指定します:

```bash
# GitHub shorthand
hermes profile install github.com/you/research-bot

# Full HTTPS
hermes profile install https://github.com/you/research-bot.git

# SSH
hermes profile install git@github.com:you/research-bot.git

# Self-hosted, GitLab, Gitea, Forgejo — any Git host
hermes profile install https://git.example.com/team/research-bot.git

# Private repo using your configured git auth
hermes profile install git@github.com:your-org/internal-bot.git

# Local directory during development (no git push needed)
hermes profile install ~/my-profile-in-progress/
```

### エージェント名のオーバーライド [#override-the-profile-name]

同じ配布を異なるエージェント名で使いたい2人のユーザー:

```bash
# Alice
hermes profile install github.com/acme/support-bot --name support-us --alias
# Bob (same distribution, different local name)
hermes profile install github.com/acme/support-bot --name support-eu --alias
```

### 環境変数を記入する

リサーチの例では、エージェントのディレクトリに `.env.EXAMPLE` が含まれます:

```
# Environment variables required by this Hermes distribution.
# Copy to `.env` and fill in your own values before running.

# OpenAI API key (for model access)
# (required)
OPENAI_API_KEY=

# SerpAPI key for web search
# (optional)
# SERPAPI_KEY=
```

`.env` がすでに存在する場合は、不足している項目だけを追加します。存在しない場合は、`.env.EXAMPLE` を非公開の `.env` の出発点として使ってください。値は決してコミットしないでください。

すでにシェル環境にあった必須キー（例えば `~/.zshrc` でエクスポートされている `OPENAI_API_KEY`）は、インストール時に `✓ set` とマークされます — `.env` で重複させる必要はありません。

### インストールしたものを確認する

```bash
hermes profile info research-bot
```

次が表示されます:

```
Distribution: research-bot
Version:      1.0.0
Description:  Autonomous research assistant with arXiv and web tools
Author:       Your Name
Requires:     Hermes >=0.12.0
Source:       github.com/you/research-bot
Installed:    2026-05-08T17:04:32+00:00

Environment variables:
  OPENAI_API_KEY (required) — OpenAI API key (for model access)
  SERPAPI_KEY (optional) — SerpAPI key for web search
```

`hermes profile list` も `Distribution` カラムを表示するので、どのエージェントがリポジトリ由来で、どれを手作りしたのかが一目で分かります:

```
 Profile          Model                        Gateway      Alias        Distribution
 ───────────────    ───────────────────────────    ───────────    ───────────    ────────────────────
 ◆default         claude-sonnet-4              stopped      —            —
  coder           gpt-5                        stopped      coder        —
  research-bot    claude-opus-4                stopped      research-bot research-bot@1.0.0
  telemetry       claude-sonnet-4              running      telemetry    telemetry@2.3.1
```

### 更新

```bash
hermes profile update research-bot
```

何が起こるか:

1. 記録されたローカルディレクトリを再度読み取るか、リモートリポジトリを再クローンします。
2. 配布所有のファイル（SOUL、mcp.json）と同梱されたスキルを置き換え、その後 `cron/jobs.json` をジョブidごとにマージします。あなた自身のジョブは残り、同梱されたジョブの定義はあなたの一時停止/有効の選択を変えずに更新され、新たに同梱されたジョブは一時停止状態で届きます。
3. `--force-config` を渡さない限り、あなたの `config.yaml` を**保持します**。通常の更新でも、ファイルをコピーする前に既存の設定とリリース内の設定を確認します。どちらかが読み取れない、または無効な場合は、ローカルのファイルを修正するか、修正版のリリースを入手して再試行してください。`update --force-config` と `install --force` も、既存の設定を置き換える際にあなたの承認を維持します。
4. ユーザーデータには**一切手を触れません**: メモリ、セッション、認証、`.env`、ログ、状態。

**変更が競合する場合** は、まず作業中のコピーをバックアップしてください。2つ目のプロファイル（直接インストールでの `--name`）で新しいバージョンとあなたの編集を比較し、必要な変更をマージします。例えば、直接更新では、`palette-decision` の新しいテンプレートが、あなたが編集したテンプレートを置き換えることがあります。別の名前を持つ別のスキルは、別のまま残ります。カスタマイズしたルーチンは、再開する前にプロンプトとスケジュールをもう一度確認してください。

Marketのエージェントを置き換えるために強制インストールを使わないでください。Marketの更新では、新しいエージェントの固定コミットとプラグイン、アクセス要求、費用を、レビューしたバージョンと比較します。保持されたとマークされた競合は、あなたのローカルの編集が引き続き使われることを意味し、そのファイルの新しいバージョンが適用されたことを意味しません。プラグインがプラグインカタログから削除された場合は、最新のブランチに切り替えるのではなく、レビュー済みの代替を待ってください。エージェントのコピーの1つが不要になったからといって、共有プラグインを削除しないでください。

### 削除

```bash
hermes profile delete research-bot
```

削除のプロンプトは、確認を求める前に配布情報を表示します:

```
Profile: research-bot
Path:    ~/.hermes/profiles/research-bot
Model:   claude-opus-4 (anthropic)
Skills:  12
Distribution: research-bot@1.0.0
Installed from: https://github.com/you/research-bot

This will permanently delete:
  • All config, API keys, memories, sessions, skills, cron jobs
  • Command alias (~/.local/bin/research-bot)

Type 'research-bot' to confirm:
```

そのため、エージェントがどこから来たのか分からないまま、あるいは再インストールできないまま、誤って削除してしまうことはありません。

---

## ユースケースとパターン

### 個人: 1つのエージェントを複数マシンで同期する

ノートPCでリサーチアシスタントを構築しました。同じエージェントをワークステーションでも使いたいとします。

```bash
# Laptop — create .gitignore first (see "For authors" Step 3), then:
cd ~/releases/research-bot   # clean authored files only
git init -b main
git add .gitignore distribution.yaml SOUL.md skills/
git diff --cached
git commit -m "initial"
git remote add origin git@github.com:you/research-bot.git
git push -u origin main

# Workstation
hermes profile install github.com/you/research-bot --alias
# Fill in .env. Done.
```

ノートPCから変更をプッシュした後、ワークステーションで `hermes profile update research-bot` を実行します。メモリはマシンごとに残ります — ノートPCは自分の会話を、ワークステーションは自分の会話を覚えており、衝突しません。

### チーム: レビュー済みの社内エージェントを配布する

エンジニアリングチームが、特定のSOUL、特定のスキル、そしてすべてのPRをそれに通すcronを備えた、共有のPRレビューボットを欲しがっているとします。

```bash
# Engineering lead — create .gitignore first (see "For authors" Step 3), then:
cd ~/releases/pr-reviewer   # clean authored files only
git init -b main
git remote add origin git@github.com:your-org/pr-reviewer.git
git add .gitignore distribution.yaml SOUL.md skills/ cron/jobs.json
git diff --cached
git commit -m "v1.0 PR reviewer"
git tag v1.0.0
git push -u origin main --tags    # push to your company's internal Git host

# Each engineer
hermes profile install git@github.com:your-org/pr-reviewer.git --alias
# Fill in .env with their own API key (billed to them), .env.EXAMPLE points at what's required
pr-reviewer chat
```

リードがデフォルトブランチに変更を公開すると、エンジニアはそれをレビューして `hermes profile update pr-reviewer` を実行できます。ルーチンは有効にする前にレビューしてください。

### コミュニティ: 公開エージェントを公開する [#community-publish-a-public-agent]

公開GitのURLを共有することと、エージェントマーケットプレイスに参加することは、別々のステップです。レビュー済みの掲載を行うには:

1. すでに使っているエージェントをパッケージ化するには、そこから [これらのファイル](../developer-guide/agent-catalog-submission.md#path-a-package-an-agent-you-already-built) をコピーします。新しく始めるには、[Palette Notes](https://github.com/NousResearch/hermes-agent/tree/main/apps/docs/agent-marketplace-example/palette-notes) をクリーンなパッケージフォルダ、例えば自分のリポジトリの `agents/palette-notes/` にコピーします。名前、クレジット、バージョン、タスクを変更してください。パーソナリティは `SOUL.md` に置き、スキルは補助ファイルもすべて含めて維持します。
2. `distribution.yaml` では、スターターの手順、プロンプト、スキルの要約（`playbooks` フィールド）、ルーチンの要約を `marketplace` の下に置きます。セットアップの宣言はトップレベルに置いてください。プラグインのエントリは、レビュー済みのカタログプラグインを指定し、それが `required` かどうかを示します。エージェントには、カタログの現在のバージョンが提供されます。Accent Pickerのようなオプションの拡張には `false` を使います。プラグインのコード、アカウントデータ、権限付与の設定は決して同梱しないでください。ルーチンのプロンプトとスケジュールは `cron/jobs.json` に置き、`marketplace.routines` では、その安定した `id` と `description` だけを使います。
3. ローカルディレクトリからパッケージをテストします。レビューしたパッケージのコミットを公開し、[コミュニティ掲載テンプレート](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/agent-marketplace-example/palette-notes.yaml.in) に記入します。その `repo`、相対パスの `subdir`、40文字の小文字16進数による完全な `sha` は、プラグインではなく **エージェント** を特定するものです。ルートにある場合は `subdir` を省略します。掲載情報はフラットなプレビューです。スケジュールと配信先は含めますが、ルーチンのプロンプトは含めません。新しいリリースには、タグだけでなく新たなレビューが必要です。
4. [エージェントの提出](../developer-guide/agent-catalog-submission.md) に従って掲載情報を検証し、レビューに提出します。オプションのセットアップを省略した場合に何が動作し、必須の接続によって何が使えるようになるかを説明してください。

### プロダクト: こだわりのエージェントを提供する

Hermesの上に何かを構築しました — コンプライアンス監視ハーネス、カスタマーサポートスタック、ドメイン特化のリサーチプラットフォームなど。それをプロダクトとして配布したいとします。

```yaml
# distribution.yaml
name: telemetry-harness
version: 2.3.1
description: "Compliance telemetry harness — monitors and reviews regulated workflows"
hermes_requires: ">=0.13.0"
author: "Acme Compliance Inc."
license: "Commercial"

env_requires:
  - name: ACME_API_KEY
    description: "Your Acme Compliance license key (email support@acme.com)"
    required: true
  - name: OPENAI_API_KEY
    description: "OpenAI API key for model access"
    required: true
  - name: GRAPHITI_MCP_URL
    description: "URL for your Graphiti knowledge graph instance"
    required: false
    default: "http://127.0.0.1:8000/sse"
```

顧客は単一のコマンドでインストールします。インストールのプレビューが、どのキーを用意すべきかを正確に伝えます。更新はあなたが新しいリリースをタグ付けした瞬間に展開されます。そして顧客のコンプライアンスデータ（`memories/`、`sessions/`）が顧客のマシンを離れることは決してありません。

### 一時利用: 共有インフラ上での使い捨てスクリプト

あなたは運用リードです。本番インシデントを診断する一時的なエージェント — 適切なツールとMCP接続を備えた既製のSOUL — が欲しく、それを今後1週間、3人のオンコールエンジニアのノートPCで動かしたいとします。

```bash
# You — create .gitignore first (see "For authors" Step 3), then:
# Build the profile, commit, push a private repo
git push -u origin main

# Each on-call
hermes profile install git@github.com:your-org/incident-2026-q2.git --alias

# Incident resolved — tear it down
hermes profile delete incident-2026-q2
```

インストールと削除のサイクルは、使い捨てにできるほど安価です。

---

## レシピ

### 特定のバージョンに固定する

:::note
CLIからの直接インストールでは、Git URLに `#v1.2.0` を付けないでください。レビュー済みのリビジョンを含むローカルディレクトリからインストールし、そのソースを変えずに維持します。記録されたバージョンとソースは `hermes profile info <name>` で確認してください。Marketの掲載には別途コミットの固定があり、表示バージョンは固定ではありません。
:::

### 自分のバージョンと最新版を比較する

```bash
# Your installed version
hermes profile info research-bot | grep Version

# Latest upstream (without installing)
git ls-remote --tags https://github.com/you/research-bot | tail -5
```

### 更新をまたいでローカルの設定カスタマイズを維持する

デフォルトの更新動作はすでにこれを行っています: `config.yaml` は保持されます。念のため、ローカルの調整は配布が所有しないファイルに書き込んでください:

```yaml
# ~/.hermes/profiles/research-bot/local/my-overrides.yaml
# (distribution never touches local/)
```

…そして必要に応じて `config.yaml` やSOULからそれを参照します。

### クリーンなコピーを試す [#force-a-clean-re-install]

動作しているプロファイルを上書きするより、2つ目のコピーを使うことをおすすめします:

```bash
hermes profile install github.com/you/research-bot --name research-bot-clean
```

古いプロファイルを削除すると、そのローカルデータも削除されます。削除を検討する前にバックアップしてください。汎用のCLI配布では、更新時の `--force-config` により、同梱された `config.yaml` にリセットされます。これは、プラグイン、ソース、Marketの所有権の競合を解決するものではありません。

### フォークしてカスタマイズする

標準のgitワークフローです — 配布はただのリポジトリです:

```bash
# Fork the repo on GitHub, then install your fork
hermes profile install github.com/yourname/forked-research-bot --alias

# Edit the release files in your fork, not in the installed copy.
# After reviewing and pushing changes to the default branch:
hermes profile update forked-research-bot
```

### プッシュする前に配布をテストする

クリーンな `research-bot` リリースフォルダの親ディレクトリから:

```bash
hermes profile install ./research-bot --name research-bot-test
hermes profile info research-bot-test
hermes -p research-bot-test cron list --all

# After revising the release files in ./research-bot:
hermes profile update research-bot-test
hermes -p research-bot-test cron list --all
```

同じルーチンIDが1回だけ現れること、それが一時停止のままであること、無関係なローカルのスキルやメモが変わっていないことを確認してください。

---

## エージェントファイルのエクスポートとインポート [#export-and-import-a-profile-file]

バージョニングが不要なら、リポジトリは省略できます。`/backup export` はエージェントを1つの `.tar.gz` にまとめ、`/backup import` は受け取った側でそれを新しいエージェントとして展開します。認証情報は書き出しの際に取り除かれます。

### エクスポート

CLI、TUI、またはデスクトップのチャットで:

```
/export                          # the active profile → managed profile-exports/<name>-<timestamp>.tar.gz
/export research-bot             # a named profile
/export research-bot -o ~/Desktop/research-bot.tar.gz
```

`-o` を指定しない場合、CLIとTUIはアーカイブを現在の作業ディレクトリではなく、
デフォルトのHermesホーム配下にあるHermes管理の `profile-exports/` ディレクトリに置きます。
これにより、日常的なエクスポートがソースのチェックアウトに紛れ込むことを防ぎ、
生成されたエージェントのスナップショットがリポジトリのソースファイルと誤認されることを
防ぎます。Hermesホーム自体がGitのチェックアウト内にある場合（一部の
Docker/カスタムデプロイメント）、アーカイブは `~/.hermes-profile-exports/` に、
それができなければOSの一時ディレクトリ配下のユーザーごとのディレクトリに置かれます — チェックアウト内に
置かれることは決してありません。安全な自動の保存先がまったく存在しない場合（すべての候補が
Gitのチェックアウト内にある場合）、エクスポートは「No safe automatic
export destination」として拒否されるため、チェックアウトの外のパスを `-o` で
指定する必要があります。明示的な `-o` のパスは、アーカイブの保存先を意図的に
選んだ場合には引き続き尊重されます。

または、シェルから同じ仕組みで:

```bash
hermes profile export research-bot
hermes profile export research-bot -o ./research-bot.tar.gz
```

**デスクトップアプリ** には3つの入口があり、いずれもネイティブの保存ダイアログが開きます:

- **⌘K → Export profile…**
- エージェントレールにあるエージェントの四角を右クリック → **Export agent…**
- レールの **+** の隣にあるインポートボタンが逆方向を担います

デスクトップからのエクスポートには、CLIにはない追加のファイルが1つ含まれます: `desktop.json` で、スキン、ライト/ダークモード、スキンが必要とするカスタムテーマの定義、エージェントのレールの色、ウィンドウのレイアウトを運びます。デスクトップから共有されたエージェントが、あなたのものと同じように *振る舞う* だけでなく、同じように *見える* のはこのためです。

### インポート

```
/import ~/Downloads/research-bot.tar.gz
/import ~/Downloads/research-bot.tar.gz --name research-bot-2
```

```bash
hermes profile import ./research-bot.tar.gz
hermes profile import ./research-bot.tar.gz --name research-bot-2
```

`--name` を渡さない限り、エージェント名はアーカイブから推測されます。既存のエージェントへの上書きインポートは拒否されます — 先に古いものをリネームするか削除してください。名前が既存のコマンドと衝突しない場合は、シェルラッパー（`research-bot` → `hermes -p research-bot`）が作成されます。

デスクトップアプリでインポートすると、`desktop.json` のオーバーレイも適用され、新しいエージェントの新しいチャットに移動します。デスクトップで作成したアーカイブをCLIからインポートしても問題ありません — オーバーレイのファイルはディスク上に一緒に置かれ、次にデスクトップでそのエージェントを開いたときに適用されます。

:::note
`default` としてインポートすることはできません — その名前は組み込みのルートエージェント（`~/.hermes`）です。`--name something-else` を渡してください。
:::

### エクスポートファイルに含まれるもの [#what-an-export-file-contains]

どちらの種類のエージェントでも常に除外されるもの: `auth.json`、`.env`、およびHermesがエージェントから読み取るその他の認証情報ストア（WeChatの `weixin/accounts/` などのOAuthとボットトークンのファイル、`honcho.json`、`mcp-tokens/`、`vault/`、`proxy/` 内のiron-proxyのキー、`chrome-debug/` 内の `/browser connect` 用のものを含むブラウザプロファイル、プラットフォームのセッションとペアリングストア、Graph webhookの `clientState` を含むTeamsパイプラインの `teams_pipeline_store.json`）、そしてルートまたはスキル配下にネストされた `.ssh/`、`.aws/`、`.gnupg/`、`.kube/`、`.docker/`、`.azure/`、`.config/gh/`、`.config/gcloud/`、`.envrc`。あなたのAPIキーがマシンの外に出ることはありません。`honcho.json` と `mem0.json` は設定の隣にプロバイダーのAPIキーを保持していることがあるため、インポート後は `hermes honcho setup` または `hermes memory setup` を再度実行してください。

**デフォルトエージェント**（`~/.hermes`）は許可リストを通じてエクスポートされます — 既知のHermesの成果物のみであるため、ホームディレクトリに置かれた無関係なファイルが紛れ込むことはありません:

`config.yaml`、`SOUL.md`、`MEMORY.md`、`USER.md`、`todo.json`、`system_prompt.md`、`AGENTS.md`、`CLAUDE.md`、`.cursorrules`、`skills/`、`plugins/`、`cron/`、`scripts/`、`sessions/`、`memories/`、`knowledge/`、`preferences/`、そしてデスクトップが用意した場合は `desktop.json`。

**名前付きエージェント**（`~/.hermes/profiles/<name>`）は、それらの認証情報ストア、`home/`（Hermesのツールサブプロセスの `HOME` で、`git`、`ssh`、`gh`、`npm`、スキルのCLIが認証情報を保持する場所）、そしてHermesがそれらについて保持する復旧用のコピー（`backups/`、`state-snapshots/`、すべての `auth.json.*` や `.env.bak*`、`hermes update` が書き出す `config.yaml.bak-<timestamp>` のコピー）を除いたディレクトリ全体をコピーします。`config.yaml.bak-my-note` のように自分で名前を付けたコピーはエクスポートされ、そのシークレットは `config.yaml` と同様に伏せ字にされます。こちらは範囲が広く — エージェントに `state.db`、ログ、キャッシュがあれば、それらもアーカイブに含まれ、ファイルは大きくなります。

残ったものは、パッケージ化される前にスクラブされます。テキストファイル内のシークレットらしい文字列は、1 MB未満であればファイル名にかかわらずマスクされます（`.env.old` や鍵ファイルなど）。`config.yaml`（および自分で名前を付けたそのコピー）では、`api_key`、`password_hash`、`secret`、`Authorization` ヘッダーなど、認証情報のキーの下にあるすべての値が、リスト内も含めて `'***'` になります。参照（`${VAR}`、`op://…`）、認証情報ファイルのパス、認証情報とまとめられた設定（`enabled`、`endpoint`）は維持されます。インポート後に、マスクされたキーを再設定してください。一般的なテキスト拡張子を持たないファイルへのリンクは、コピーではなくリンクとしてパッケージ化されます。

:::caution[送る前にアーカイブを確認する]
エクスポートはエージェントのスナップショットであり、厳選されたリリースではありません。配布とは異なり、`memories/`、`sessions/`、`USER.md` を **含むことがあります** — そして、スキル、メモリ、ペルソナに書き込んだ個人的な内容をスキャンするものは何もありません。認証情報ストアはファイル名に基づいて除外され、シークレットらしい文字列はマスクされますが、それ以外にあなたが書いた内容は検査されません。

他の人と共有する前に、中身を一覧表示してください:

```bash
tar -tzf research-bot.tar.gz | less
```

渡したくない会話履歴が含まれている場合は、代わりに [配布](#for-authors-publishing-a-distribution) を公開してください — 配布がメモリやセッションを同梱することはありません。

展開済みかどうかにかかわらず、エクスポートファイルをマーケットプレイスに提出しないでください。代わりにコピーすべき少数のファイルは、[エージェントの提出](../developer-guide/agent-catalog-submission.md) に記載されています。

:::

## 配布に（決して）含まれないもの [#whats-not-in-a-distribution-ever]

インストーラーは、作者が誤って同梱した場合でも、次のパスをハードに除外します。これをオーバーライドできる設定オプションはありません — この安全ガードは、リグレッションテスト済みの不変条件です:

- `auth.json` — OAuthトークン、プラットフォームの認証情報
- `.env` — APIキー、シークレット
- `memories/` — 会話メモリ
- `sessions/` — 会話履歴
- `state.db`、`state.db-shm`、`state.db-wal` — セッションのメタデータ
- `logs/` — エージェントとエラーのログ
- `workspace/` — 生成された作業ファイル
- `plans/` — スクラッチのプラン
- `home/` — Dockerバックエンドにおけるユーザーのホームマウント
- `*_cache/` — 画像 / 音声 / ドキュメントのキャッシュ
- `local/` — ユーザー予約のカスタマイズ名前空間

インストールする人として配布をクローンすると、これらはエージェントディレクトリに単純にコピーされません。更新しても、あなたのコピーはそのまま残ります。同じ配布を5台のマシンにインストールした場合、このデータの分離された5つのセット — マシンごとに1つ — を持つことになります。

:::caution
この除外は、**インストールする人のマシン上でのインストール / 更新時** に実行されます。作者が機密性のある/不要なファイルをコミットすることを防ぐものでは **ありません**。作者は [`.gitignore`](#step-3--create-a-gitignore-before-the-first-commit) を使って、シークレットをリポジトリから除外する必要があります。
:::

## セキュリティと信頼

エージェント配布は、デフォルトでは署名されていません。あなたは次を信頼することになります:

- **gitホスト**（GitHub / GitLab / その他）が、作者がプッシュしたバイトを提供してくれること。
- **作者**が、悪意のあるSOUL、スキル、cronジョブを同梱しないこと。

配布に含まれる新しいルーチンは **一時停止状態で届きます**。`hermes -p <name> cron list --all` で確認し、信頼できるジョブだけを再開してください。新規インストールでは、作者によるシェルフックの承認、プラグインのケイパビリティの付与、保存済みの `command_allowlist` エントリ、信頼済みディレクトリ（`skills.trusted_project_dirs`、`lsp.trusted_workspaces`）、Hermesがエージェントのキーを読み込む間にプログラムを実行する設定（`secrets.command`、`secrets.onepassword.binary_path`）、およびあなたのBitwardenまたは1Password Connectのトークンを受け取るサーバー（`secrets.bitwarden.server_url`、またはトップレベルの `BWS_SERVER_URL`、`BWS_CONFIG_FILE`、`OP_CONNECT_HOST`。これに伴い `secrets.bitwarden.enabled` または `secrets.onepassword.enabled` も取り除かれるため、そのソースを再び有効にする前にサーバーを設定してください）が取り除かれます。インストーラーは、取り除いたディレクトリ、プログラム、サーバー設定の名前を示します。必要であれば自分で設定してください。`config.yaml` のその他のトップレベルの名前は維持されますが、一覧には表示されません。あなたが設定していない場合、ゲートウェイはそれらを環境変数として使用します。これには、`HOME`、`BWS_PROFILE`、`OP_CONFIG_DIR`、プロキシや証明書の設定など、Bitwardenや1Passwordのプログラムも使う名前が含まれるため、そのエージェントで自分のBitwardenまたは1Passwordのトークンを使う前に `config.yaml` を読んでください。ユーザープラグインが宣言しているケイパビリティを確認して付与するには、`hermes -p <name> plugins enable <plugin>` を対話的に実行します。更新では、`--force-config` を付けた場合でも、あなたの承認が維持されます。SOUL.mdとスキルは、そのエージェントとチャットを始めた時点で有効になるため、知らない人からインストールする場合は、最初の実行前にそれらを読んでください。

大まかな例え: 配布のインストールは、ブラウザ拡張機能やVS Code拡張機能のインストールに似ています。摩擦は少なく、力は大きく、ソースを信頼します。社内の配布には、プライベートリポジトリと普段のgit認証を使ってください — 新たに設定するものはありません。

## 内部の仕組み

実装の詳細、正確なCLIの挙動、すべてのフラグについては、[エージェントコマンドリファレンス](../reference/profile-commands.md#distribution-commands)を参照してください。

要点:

- `install`、`update`、`info` は `hermes profile` の中にあります — 並行したコマンドツリーではありません。
- 基本的な直接インストールには、YAMLマニフェストの `name` が必要です。Marketのレビュー用スキーマはより厳格です。
- Gitからの直接インストールでは、ローカルの `git` バイナリと、そこに設定された認証を使用します。
- クローン後、`.git/` は取り除かれます — インストールされたエージェント自体はgitチェックアウトではないため、「しまった、配布のgit履歴に `.env` を誤ってコミットしてしまった」という罠を避けられます。
- 予約済みのエージェント名（`hermes`、`test`、`tmp`、`root`、`sudo`）は、一般的なバイナリとの衝突を避けるため、インストール時に拒否されます。

## 関連項目

- [エージェント](./profiles.md) — 基本概念
- [エージェントコマンドリファレンス](../reference/profile-commands.md) — すべてのフラグ、すべてのオプション
- [`hermes profile export` / `import`](../reference/profile-commands.md#hermes-profile-export) — [エクスポートファイル](#export-and-import-a-profile-file) のCLI版
- [スラッシュコマンドリファレンス](../reference/slash-commands.md) — `/backup export`、`/backup import`、およびその他すべてのチャット内コマンド
- [HermesでSOULを使う](../guides/use-soul-with-hermes.md) — パーソナリティの作成
- [パーソナリティとSOUL](./features/personality.md) — SOULがエージェントにどう組み込まれるか
- [スキルカタログ](../reference/skills-catalog.md) — 同梱できるスキル

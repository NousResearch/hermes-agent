<p align="center">
  <a href="https://hermesagent.com/"><img src="assets/banner.png" alt="Hermes Agent" width="100%"></a>
</p>

<h1 align="center">Hermes Agent ☤</h1>

<p align="center">
  <strong><a href="https://nousresearch.com">Nous Research</a>が開発した、自己改善型のAIエージェント</strong>
</p>

<p align="center">
  <a href="https://hermesagent.com/">hermesagent.com</a> ·
  <a href="https://hermesagent.com/docs/">ドキュメント</a> ·
  <a href="https://discord.gg/NousResearch">Discord</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center" dir="ltr">
  <a href="https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627"><img src="assets/app-store-badge.svg" height="40" alt="App StoreでiPhone版Hermes Agentをダウンロード"></a>&nbsp;
  <a href="https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile"><img src="assets/google-play-badge.png" width="134" height="40" alt="Google PlayでAndroid版Hermes Agentを入手"></a>
</p>

<p align="center" dir="ltr"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a> · <strong>日本語</strong> · <a href="README.ur-pk.md">اردو</a></p>

Hermesはあなたの好みを記憶し、過去の会話を検索し、複雑なタスクを再利用可能なスキルに変えます。ノートPCやサーバーで動かし、会話の続きはスマートフォンからどうぞ。

<details>
<summary><strong>Hermesでできること</strong></summary>

どんなモデルでも使用できます — [Nous Portal](https://portal.nousresearch.com)、OpenRouter、OpenAI、独自のエンドポイント、その他[多数](https://hermesagent.com/docs/integrations/providers)。`hermes model`で切り替え可能 — コード変更もロックインも不要です。

<table>
<tr><td><b>本格的なターミナルインターフェース</b></td><td>マルチライン編集、スラッシュコマンドの自動補完、会話履歴、割り込みとリダイレクト、ストリーミングツール出力に対応したフル機能のTUI。</td></tr>
<tr><td><b>あなたのいる場所で動く</b></td><td>Telegram、Discord、Slack、WhatsApp、Signal、CLI — すべて単一のゲートウェイプロセスから。ボイスメモの文字起こし、プラットフォームをまたいだ会話の継続性。</td></tr>
<tr><td><b>閉じた学習ループ</b></td><td>エージェント自身が管理し、定期的にナッジを行うメモリ。複雑なタスク完了後の自律的なスキル生成。使用中に自己改善するスキル。LLM要約を活用したクロスセッション想起のためのFTS5セッション検索。<a href="https://github.com/plastic-labs/honcho">Honcho</a>による弁証法的ユーザーモデリング。<a href="https://agentskills.io">agentskills.io</a>のオープン標準と互換。</td></tr>
<tr><td><b>スケジュール自動化</b></td><td>任意のプラットフォームへの配信に対応した、組み込みcronスケジューラ。日次レポート、深夜バックアップ、週次監査 — すべて自然言語で指示し、無人で実行できます。</td></tr>
<tr><td><b>委譲と並列化</b></td><td>独立したサブエージェントを生成し、並列ワークストリームを実行。Desktopでは、設定 → Model → Subagents でサブエージェントのプロバイダ、モデル、上限を選び、ルート全体を適用（Apply）します。RPC経由でツールを呼び出すPythonスクリプトを書くことで、複数ステップのパイプラインをコンテキストコストゼロのターンに圧縮します。</td></tr>
<tr><td><b>ノートPCだけでなく、どこでも動作</b></td><td>6つの組み込みターミナルバックエンド — local、Docker、SSH、Modal、Daytona、Vercel Sandbox — に加え、Singularity/Apptainerなどのプラグインバックエンドにも対応。DaytonaとModalはサーバーレス永続性を提供し、エージェントの環境はアイドル時に休止し、必要に応じて目覚めるため、セッション間のコストはほぼゼロです。月5ドルのVPSでもGPUクラスタでも動かせます。</td></tr>
<tr><td><b>研究にすぐ使える</b></td><td>次世代のツール呼び出しモデルを訓練するための、バッチでの軌跡生成。</td></tr>
</table>

</details>

## クイックインストール

<table dir="ltr">
<tr>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/desktop#downloads"><img src="assets/install-desktop.svg" width="32" height="32" alt=""><br><strong>Hermes Desktop</strong></a>
    <p dir="auto">macOS、Windows、Linuxでアプリを使えます。</p>
    <a href="https://hermesagent.com/desktop#downloads"><strong>Desktopをダウンロード →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="#hermes-cli"><img src="assets/install-cli.svg" width="32" height="32" alt=""><br><strong>Hermes CLI</strong></a>
    <p dir="auto">ターミナルでの作業、スクリプトの実行、SSH接続に使えます。</p>
    <a href="#hermes-cli"><strong>CLIをインストール →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/mobile#download"><img src="assets/install-mobile.svg" width="32" height="32" alt=""><br><strong>Hermes Mobile</strong></a>
    <p dir="auto">iPhoneやAndroidで会話を続けられます。</p>
    <a href="https://hermesagent.com/mobile#download"><strong>アプリを入手 →</strong></a>
  </td>
</tr>
</table>

### Hermes CLI

#### Linux、macOS、WSL2

```bash
curl -fsSL https://hermesagent.com/install.sh | bash
```

#### Windows（ネイティブ、PowerShell）

> **ご注意:** WindowsネイティブはWSLなしでHermesを実行します — CLI、ゲートウェイ、TUI、ツールはすべてネイティブで動作します。WSL2を使いたい場合は、上記のLinux/macOS用ワンライナーもそのまま使えます。バグを見つけたら[Issueを起票](https://github.com/NousResearch/hermes-agent/issues)してください。

PowerShellで以下を実行します:

```powershell
iex (irm https://hermesagent.com/install.ps1)
```

ソースインストーラは、Python 3.14、Node.js、npm、pnpm、ripgrep、FFmpeg、Pythonの依存関係をPMに委ねます。
Gitがない場合は、検証済みのGit for WindowsアーカイブをHermesのツールストアに配置します。
システムのGitを置き換えることはありません。別配布のMSIX/App Installerパッケージとその更新管理については
[インストール方法](https://hermesagent.com/docs/getting-started/installation)を参照してください。

> **Android / Termux:** aarch64デバイス向けに署名付きAPTリポジトリが用意されており、`stable`チャンネル（タグ付きリリース）とプレリリースの`canary`チャンネルがあります。パッケージにはPython、Node.js、TUIが含まれます。デスクトップ/サーバー向けのインストールスクリプトではなく、[Termuxガイド](https://hermesagent.com/docs/getting-started/termux)に従ってください。
>
> **Windows:** Windowsネイティブは完全にサポートされています — 上記のPowerShellワンライナーがすべてをインストールします。WSL2を使いたい場合は、Linuxコマンドがそのまま使えます。Windowsネイティブのインストール先は`%LOCALAPPDATA%\hermes`、WSL2のインストール先はLinuxと同じく`~/.hermes`です。

インストール後:

```bash
source ~/.bashrc    # シェルを再読み込み（または: source ~/.zshrc）
hermes              # 会話開始！
```

### トラブルシューティング

#### Windows Defenderやアンチウイルスが`uv.exe`をマルウェアとして検出する

アンチウイルス（Bitdefender、Windows Defenderなど）がHermesの`bin`フォルダ（`%LOCALAPPDATA%\hermes\bin\uv.exe`）から`uv.exe`を隔離する場合、これは**誤検知**です。このファイルはAstralの`uv` — HermesがPython環境を管理するために同梱しているRust製Pythonパッケージマネージャです。MLベースのアンチウイルスエンジンは、パッケージをダウンロード・インストールする署名なしのRustバイナリを頻繁に誤検知します。

**手元のコピーが正規のものか検証するには:**

```powershell
# 必要ならGitHub CLIをインストール
winget install --id GitHub.cli

# GitHubにログイン
gh auth login

# 検証を実行
$uv = "$env:LOCALAPPDATA\hermes\bin\uv.exe"
$ver = (& $uv --version).Split(' ')[1]
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$zip = "$env:TEMP\uv.zip"
Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$ver/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing
gh attestation verify $zip --repo astral-sh/uv
Expand-Archive $zip "$env:TEMP\uv_x" -Force
(Get-FileHash "$env:TEMP\uv_x\uv.exe").Hash -eq (Get-FileHash $uv).Hash
```

attestation（証明）が「Verification succeeded」と表示され、最後の行が`True`を出力すれば問題ありません。

**Hermesをホワイトリストに登録するには:**
- **Windows Defender:** PowerShellを管理者として実行 → `Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\hermes\bin"`
- **Bitdefender:** Bitdefenderコンソールで例外を追加（Protection > Antivirus > Settings > Manage Exceptions）
- ファイルのハッシュではなく**フォルダ**をホワイトリストに登録してください — Hermesは`uv`を更新し、バージョンごとにハッシュが変わります

詳しい背景は、Astralのアップストリームレポートを参照してください: [astral-sh/uv#13553](https://github.com/astral-sh/uv/issues/13553)、[astral-sh/uv#15011](https://github.com/astral-sh/uv/issues/15011)、[astral-sh/uv#10079](https://github.com/astral-sh/uv/issues/10079)。

---

## はじめに

```bash
hermes              # インタラクティブCLI — 会話を開始
hermes model        # LLMプロバイダとモデルを選択
hermes tools        # 有効にするツールを設定
hermes config set   # 個別の設定値をセット
hermes config get   # 個別の設定値を表示
hermes gateway      # メッセージングゲートウェイを起動（Telegram、Discord等）
hermes setup        # フルセットアップウィザードを実行（一括設定）
hermes update       # 最新バージョンへ更新
hermes doctor       # 問題を診断
```

📖 **[完全なドキュメント →](https://hermesagent.com/docs/)**

---

## APIキー集めをスキップ — Nous Portal

Hermesは好きなプロバイダで動作します — それは変わりません。ただ、モデル、ウェブ検索、画像生成、TTS、クラウドブラウザのために5つもの個別APIキーを集めたくないのであれば、**[Nous Portal](https://portal.nousresearch.com)**が1つのサブスクリプションでそのすべてをカバーします:

- **300以上のモデル** — `/model <name>`でいずれも選択可能
- **Tool Gateway** — ウェブ検索、画像生成（FAL）、テキスト読み上げ（OpenAI）、クラウドブラウザ（Browser Use）をすべてあなたのサブスクリプション経由でルーティング。追加アカウントは不要です。

新規インストールから1コマンド:

```bash
hermes setup --portal
```

これでOAuthによるログイン、Nousのプロバイダ設定、Tool Gatewayの有効化が行われます。何が構成されているかは`hermes portal info`でいつでも確認できます。詳細は[Tool Gatewayドキュメントページ](https://hermesagent.com/docs/user-guide/features/tool-gateway)を参照してください。

ツールごとに独自のキーを使うこともいつでも可能です — ゲートウェイはバックエンド単位であり、全か無かではありません。

---

## CLIとメッセージングのクイックリファレンス

Hermesには2つのエントリポイントがあります: `hermes`でターミナルUIを起動するか、ゲートウェイを起動してTelegram、Discord、Slack、WhatsApp、Signal、Emailから対話します。会話が始まれば、多くのスラッシュコマンドは両インターフェースで共通です。

| アクション | CLI | メッセージングプラットフォーム |
|---------|-----|---------------------|
| 会話を開始 | `hermes` | `hermes gateway setup` + `hermes gateway start`を実行し、ボットにメッセージを送信 |
| 新しい会話を開始 | `/new` または `/reset` | `/new` または `/reset` |
| モデルを変更 | `/model [provider:model]` | `/model [provider:model]` |
| パーソナリティを設定 | `/personality [name]` | `/personality [name]` |
| 直前のターンを再試行・取り消し | `/retry`、`/undo` | `/retry`、`/undo` |
| コンテキスト圧縮 / 使用量確認 | `/compress`、`/usage`、`/insights [--days N]` | `/compress`、`/usage`、`/insights [days]` |
| スキルを参照 | `/skills` または `/<skill-name>` | `/<skill-name>` |
| 現在の作業を中断 | `Ctrl+C` または新規メッセージ送信 | `/stop` または新規メッセージ送信 |
| プラットフォーム固有のステータス | `/platforms` | `/status`、`/sethome` |

完全なコマンド一覧は[CLIガイド](https://hermesagent.com/docs/user-guide/cli)と[メッセージングゲートウェイガイド](https://hermesagent.com/docs/user-guide/messaging)を参照してください。

---

## ドキュメント

すべてのドキュメントは **[hermesagent.com/docs](https://hermesagent.com/docs/)** にあります:

| セクション | 内容 |
|---------|---------------|
| [クイックスタート](https://hermesagent.com/docs/getting-started/quickstart) | インストール → セットアップ → 2分で最初の会話 |
| [CLIの使い方](https://hermesagent.com/docs/user-guide/cli) | コマンド、キーバインド、パーソナリティ、セッション |
| [設定](https://hermesagent.com/docs/user-guide/configuration) | 設定ファイル、プロバイダ、モデル、全オプション |
| [メッセージングゲートウェイ](https://hermesagent.com/docs/user-guide/messaging) | Telegram、Discord、Slack、WhatsApp、Signal、Home Assistant |
| [セキュリティ](https://hermesagent.com/docs/user-guide/security) | コマンド承認、DMペアリング、コンテナ隔離 |
| [ツールとツールセット](https://hermesagent.com/docs/user-guide/features/tools) | 40以上のツール、ツールセットシステム、ターミナルバックエンド |
| [スキルシステム](https://hermesagent.com/docs/user-guide/features/skills) | 手続き的記憶、Skills Hub、スキルの作成 |
| [メモリ](https://hermesagent.com/docs/user-guide/features/memory) | 永続メモリ、ユーザープロファイル、ベストプラクティス |
| [MCP統合](https://hermesagent.com/docs/user-guide/features/mcp) | 任意のMCPサーバーを接続して機能を拡張 |
| [Cronスケジューリング](https://hermesagent.com/docs/user-guide/features/cron) | プラットフォーム配信付きのスケジュールタスク |
| [コンテキストファイル](https://hermesagent.com/docs/user-guide/features/context-files) | 全会話に影響するプロジェクトコンテキスト |
| [アーキテクチャ](https://hermesagent.com/docs/developer-guide/architecture) | プロジェクト構造、エージェントループ、主要クラス |
| [コントリビューション](https://hermesagent.com/docs/developer-guide/contributing) | 開発セットアップ、PRプロセス、コードスタイル |
| [CLIリファレンス](https://hermesagent.com/docs/reference/cli-commands) | 全コマンドとフラグ |
| [環境変数](https://hermesagent.com/docs/reference/environment-variables) | 環境変数の完全リファレンス |

---

## OpenClawやその他のエージェントからの移行

OpenClaw、Claude Code、Codex CLI、Cursorから移行する場合、Hermesは設定、メモリ、スキルをインポートできます（OpenClawの場合は、指定すればAPIキーも）。

**セットアップ時:** `hermes setup`は他のエージェントからインポートするかを尋ね、見つかったもの（`~/.openclaw`、`~/.claude`、`~/.codex`、`~/.cursor`）を事前に選択した状態にし、公式の`agent-importers`プラグインをインストールしたうえで、まずプレビューを表示してからインポートを実行します。

**インストール後はいつでも:**

```bash
hermes plugins install agent-importers          # プロファイルごとに1回
hermes import-agent openclaw                    # インタラクティブ移行（フルプリセット）
hermes import-agent openclaw --dry-run          # 何が移行されるかをプレビュー
hermes import-agent openclaw --migrate-secrets  # 許可リストのAPIキーも移行
hermes import-agent claude-code                 # または codex / cursor
```

OpenClawからのインポート対象:

- **SOUL.md** — ペルソナファイル
- **メモリ** — MEMORY.mdとUSER.mdのエントリ
- **スキル** — ユーザー作成スキル → `~/.hermes/skills/openclaw-imports/`
- **コマンド許可リスト** — 承認パターン
- **メッセージング設定** — プラットフォーム設定、許可ユーザー、作業ディレクトリ
- **APIキー** — 許可リストに含まれるシークレット（Telegram、OpenRouter、OpenAI、Anthropic、ElevenLabs）。`--migrate-secrets`指定時のみ
- **TTSアセット** — ワークスペースの音声ファイル
- **ワークスペース指示** — AGENTS.md（`--workspace-target`使用時）

従来の`hermes claw migrate`も引き続き使えます。詳しくは[OpenClaw移行ガイド](https://hermesagent.com/docs/guides/migrate-from-openclaw)と[他のエージェントからのインポート](https://hermesagent.com/docs/user-guide/import-from-other-agents)を参照してください。

---

## コントリビューション

コントリビューションを歓迎します！開発セットアップ、コードスタイル、PRプロセスについては[コントリビューションガイド](https://hermesagent.com/docs/developer-guide/contributing)を参照してください。

アクティベーション、日常的な使い方、依存関係の変更、環境からの離脱については、まず[PM開発者ワークフロー](apps/docs/content/en/reference/package-management.md#developer-workflow)を参照してください。
独立したテスト環境と検証コマンドについては[Development Setup](CONTRIBUTING.md#development-setup)で説明しています。

---

## コミュニティ

- 💬 [Discord](https://discord.gg/NousResearch)
- 📚 [Skills Hub](https://agentskills.io)
- 🐛 [Issues](https://github.com/NousResearch/hermes-agent/issues)
- 🔌 [computer-use-linux](https://github.com/avifenesh/computer-use-linux) — Hermesや他のMCPホスト向けのLinuxデスクトップ制御MCPサーバー。AT-SPIアクセシビリティツリー、Wayland/X11入力、スクリーンショット、コンポジタのウィンドウターゲティングに対応。
- 🔌 [HermesClaw](https://github.com/AaronWong1999/hermesclaw) — コミュニティ製WeChatブリッジ: 同じWeChatアカウントでHermes AgentとOpenClawを動かせます。

---

## ライセンス

MIT — [LICENSE](LICENSE)を参照。

**フォークとサードパーティの認証情報:** Hermes Agentのオープンソースのフォークや再配布物では、独自のGoogle Cloud OAuthクライアントを用意する必要があり、Nous ResearchのクライアントIDを再利用してはいけません。フォーク独自のクライアントは、Googleの承認を得ない限りConnect with Geminiを利用できません。

[Nous Research](https://nousresearch.com)が構築。

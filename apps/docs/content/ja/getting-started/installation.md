---
sidebar_position: 2
title: "インストール"
seo_title: "Hermes Agent のインストール: 公式ガイド | Nous Research"
description: "デスクトップバンドル、ソースインストーラー、Docker、Nix、または Termux APT パッケージで Hermes Agent をインストールする"
---

# インストール

2 分足らずで Hermes Agent を動かせます！

:::tip[プラットフォームサポート]
完全なプラットフォームサポートマトリクス（サポートされる OS、配布方法、
プラットフォームに依存する機能）については、**[プラットフォームサポート](./platform-support.md)** を参照してください。
:::

## クイックインストール
### macOS、Windows、Linux のデスクトップパッケージ [#desktop-packages-on-macos-windows-and-linux]

macOS または Windows 向けの **Stable** は
[Hermes の Web サイト](https://hermesagent.com/)からダウンロードします。Linux で、お使いの Stable リリースに
AppImage が掲載されていない場合は、[`install.sh`](#linux--macos--wsl2) を使用してください。
`scripts/build-bundle.sh` で AppImage をビルドすることもできます（
[デスクトップビルドガイド](https://github.com/NousResearch/hermes-agent/blob/main/apps/desktop/BUILDING.md)を参照）。
ローカルビルドは特定コミットの単発ビルドです。CLI コマンドは
`hermes-<short-sha>` になり、自動では更新されません。

- **Windows（Windows 11 22H2 / `10.0.22621.0` 以降、x64 または ARM64）:**
  Microsoft Store からインストールするか、`.appinstaller` ファイルをダウンロードして
  Windows App Installer で開きます。署名済みの MSIX バンドルがインストールされ、
  その更新元が登録されます。Microsoft Store のパッケージは Store 側で別途管理されます。
- **macOS（macOS 13 Ventura 以降、Apple Silicon `arm64`）:** DMG を開き、`Hermes Agent.app` を
  アプリケーションフォルダにコピーします。ZIP アーティファクトには、アプリ内アップデーターが使用する
  署名済みアプリが含まれています。
- **Linux（AppImage、`x86_64` または `arm64`）:** `.AppImage` を実行可能にして
  （`chmod +x HermesBundled-*.AppImage`）実行します。`x86_64` では **Ubuntu 22.04 /
  Debian 12（`glibc 2.35`）** 以降（オプションの CUDA/ROCm ローカル推論エンジンには
  `glibc 2.38` が必要）、`arm64` では **Ubuntu 24.04 / Debian 13（`glibc 2.39`）** 以降が
  必要です。各ビルドを FUSE マウントから初めて起動すると、AppImage は同梱の
  `agent-payload` を
  `$XDG_DATA_HOME/hermes/bundles/<version>-<commit>-<build time>/`
  （`XDG_DATA_HOME` が未設定の場合は `~/.local/share/hermes/bundles/`）に展開します。そのため、CLI の
  シンボリックリンク（`~/.local/bin/`）とバックグラウンドゲートウェイは、AppImage の終了後も
  引き続き使用できます。展開済みの AppImage はコピーを作成せず、ペイロードをその場で
  実行します（下記の注記を参照）。Canary は、両方のアーキテクチャがインストールとチャットのチェックに
  合格した後にのみ、AppImage を掲載して Linux フィードを更新します。Stable
  リリースに Linux が含まれるのは `--with linux` でビルドされた場合だけで、Stable フィードは
  両方のビルドの公開と検証が終わった後にのみ進みます。

バンドルパッケージには、エージェント、Python、サポートされる依存関係、ビルド済みの
インターフェースが含まれています。初回起動時にそのベースランタイムをビルドすることはありません。プロバイダーへのアクセスや
オプションの連携には、引き続きネットワークアクセスが必要になる場合があります。パッケージサイズと、
ダウンロードおよびローカルでのインストール/入れ替えにかかる時間の目安については、
[バンドル版デスクトップの更新](./updating.md#bundled-desktop-updates)を参照してください。

**[Canary（ナイトリービルド）](./updating.md#canary-nightly-builds)** は、Stable と並行して
**Hermes Agent Canary**（`hermes-canary`）としてインストールされます。試す前に Hermes ホームを
バックアップしてください。両方のアプリがエージェント、設定、セッションを共有します。
[Canary のダウンロードページ](https://hermes-assets.nousresearch.com/releases/canary/index.html)には、
macOS と Windows のパッケージ、および提供されている場合は Linux の AppImage が掲載されています。

`Hermes-Setup` ブートストラップインストーラーは別物です。これはソース
インストールをダウンロードし、デスクトップアプリをビルドします。[Hermes Desktop](../user-guide/desktop.md) を参照してください。

Stable には、リモート専用のダウンロードは別途用意されていません。別のマシン上の Hermes
バックエンドで Desktop を使うには、上記のパッケージのいずれかをインストールし、
**Settings → Machines** から接続してください。
[リモートバックエンドへの接続](../user-guide/desktop.md#connecting-to-a-remote-backend)を参照してください。
Canary では、ウェルカム画面でリモート接続先を尋ねる、より小さなアプリ **Hermes Light** も
提供しています。Linux では、ウェルカム画面または **Settings → Machines** から、
ローカルエージェントを追加できます。エージェントはアプリと一緒に更新され、
削除してもチャット、メモリ、設定は残ります。

:::note[デスクトップバンドルの OS 要件と代替手段]
- **macOS デスクトップバンドル:** **Apple Silicon（`arm64`）上の macOS 13 Ventura 以降**が必要です。Intel（x86_64）Mac と macOS 12 Monterey 以前は、デスクトップバンドルではサポートされません — 下記の [CLI / ソースインストーラー（`install.sh`）](#linux--macos--wsl2)を使用してください。
- **Windows デスクトップバンドル（Microsoft Store および `.appinstaller` MSIX）:** **Windows 11 22H2 以降（`10.0.22621.0`）**、x64 または ARM64 が必要です。Windows 10、または 22H2 より前の Windows 11 では、下記の [Windows ソースインストーラー（`install.ps1`）](#windows-native)または [WSL2](../user-guide/windows-wsl-quickstart.md) を使用してください。
- **Linux デスクトップ AppImage:** `x86_64` では **Ubuntu 22.04 / Debian 12（`glibc 2.35+`）**（CUDA/ROCm ローカルエンジンには `glibc 2.38+` が必要）、`arm64` では **Ubuntu 24.04 / Debian 13（`glibc 2.39+`）** が必要で、さらに FUSE（`libfuse2` / FUSE 3）または `--appimage-extract-and-run` が必要です。`--appimage-extract-and-run` を使うと、アプリは終了時に削除される一時展開先から実行されます（`NO_CLEANUP` が設定されている場合を除く）。そのため、終了した時点で CLI リンクとバックグラウンドゲートウェイは動作しなくなります。古い glibc のシステム、musl ディストリビューション、ヘッドレスサーバーでは、下記の [`install.sh`](#linux--macos--wsl2) を使用してください。
:::

### Hermes Desktop を使わない場合:
Hermes Desktop を使わずにコマンドラインのみでインストールするには、次を実行します:

#### Linux / macOS / WSL2
```bash
curl -fsSL https://hermesagent.com/install.sh | bash
```

#### Windows（ネイティブ） [#windows-native]

PowerShell で実行します:
```powershell
iex (irm https://hermesagent.com/install.ps1) 
```

コマンドラインのみでインストールした後に Hermes Desktop をインストールして実行したい場合は、次を実行するだけです
```bash
hermes desktop
```

### Android / Termux

aarch64 の Android デバイスでは [Termux APT パッケージ](./termux.md)を使用してください。
`pkg install hermes-agent` を実行する前に、署名済みリポジトリを設定してください。
デスクトップ/サーバー向けのスクリプトは Termux のインストール経路ではありません。

### ソースインストーラーの動作内容

スクリプトはソースをクローンし、uv をブートストラップし、依存関係の準備を
PM に委ねます。PM は、バージョンが固定された Python、Node.js、npm、pnpm、ripgrep、FFmpeg を提供します。ソース
インストールでは `all` Python extra が選択されます。すべてのオプション extra ではありません。
PM は、ブラウザツールとコンピューター操作ツールもデフォルトでインストールします: ローカルブラウジング用に
Hermes が起動する、バージョン固定の Chromium（Chrome for Testing）と、
`cua-driver`（コンピューター操作ドライバー。macOS、Windows、glibc Linux 向け）です。
ダウンロードに失敗してもインストールは完了し、再試行用のコマンドが表示されます。
`browser_exec` の背後にあるブラウザドライバー（Browser Use CLI のエンジンである browser-harness）は
通常の Python 依存関係であるため、Desktop アプリを含むすべてのインストールにすでに
含まれています。PM に Chromium ビルドがない環境（Android/Termux、
musl Linux）では、Hermes は代わりに `PATH` 上のシステムの `chromium` を使用します。
その他のオプションツールは、それぞれの機能固有のインストール経路を使用します。

新規インストールでは最新の安定版リリースが入り、以降 `hermes update` はそのチャネルに
従います（[アップデート](./updating.md)を参照）。代わりに `main` の最新を
インストールするには、POSIX では `--channel main`、Windows では `-Channel main` を渡してください
（ワンライナーの場合は、先に `HERMES_INSTALL_CHANNEL=main` を設定します）。

ブラウザツールを除外するには、POSIX では `--skip-browser`、Windows では `-SkipBrowser`
を渡します。コンピューター操作ドライバーの場合は `--skip-computer-use` /
`-SkipComputerUse` です。Hermes はこれらの選択を記憶します: 以降のインストールや
`hermes update` でそれらが追加し直されることはありません。インストールしてこの選択を取り消すには、
`hermes pm install chromium` または `hermes pm install cua-driver` を実行してください。

スクリプトはランチャーを作成し、データディレクトリを準備します。対話的な実行では、
セットアップとゲートウェイの設定も呼び出されます。POSIX の `--non-interactive`、または
Windows の `-NonInteractive` は、入力が必要なステージをスキップします。オプションの
`--include-desktop` / `-IncludeDesktop` ステージは、ソースからデスクトップをビルドします。

バックグラウンドゲートウェイサービスについて事前に決めておくには、
`--install-gateway-service` / `-InstallGatewayService` または
`--no-gateway-service` / `-NoGatewayService` を渡します。どちらも
`--non-interactive` と併用できます。前者は
`hermes gateway install --if-missing --start-on-login --no-start-now` を実行します。
ゲートウェイは次回のログイン時（または `hermes gateway start`）に起動するよう設定されますが、
インストーラーが起動することはありません。サービスマネージャーのないホスト（
コンテナ、Termux）では警告が表示されますが、インストールは成功します。後者は、
サービスが不要であることを記録し、何もインストールしません。

ターミナル上では、スクリプトはステップごとに 1 行のステータスを表示し、git、uv、ビルドの出力を
Hermes データディレクトリ配下の `logs/install.log` に書き込みます。失敗したステップでは、
最後の数行とログのパスが表示されます。CI（`CI` または
`GITHUB_ACTIONS` が設定されている）、出力のリダイレクト、`--verbose` / `-Verbose`、または
`HERMES_INSTALL_VERBOSE=1` の場合は、代わりにすべてがストリーミング出力されます。

#### インストールレイアウト

| 方法 | コード | CLI エントリーポイント | デフォルトのユーザーデータ |
|---|---|---|---|
| POSIX ソーススクリプト | `~/.hermes/hermes-agent/` | `~/.local/bin/hermes` ラッパー | `~/.hermes/` |
| Windows ソーススクリプト | `%LOCALAPPDATA%\hermes\hermes-agent\` | `%LOCALAPPDATA%\hermes\bin\` | `%LOCALAPPDATA%\hermes\` |
| デスクトップバンドル（macOS / Windows） | インストールされたアプリパッケージ内 | パッケージ化されたランチャー、Windows 実行エイリアス | プラットフォームのデフォルトの Hermes データディレクトリ |
| Linux AppImage バンドル | 各ビルドを FUSE マウントから初めて起動したときに、`agent-payload` が `$XDG_DATA_HOME/hermes/bundles/<version>-<commit>-<build time>/`（デフォルトは `~/.local/share/hermes/bundles/`）に展開されます。展開済みの AppImage はその場で実行します | `~/.local/bin/` 内のシンボリックリンク: `hermes`（stable）、`hermes-canary`（canary）、`hermes-<short-sha>`（ローカルおよびその他のコミットビルド） | `~/.hermes/` |
| Docker | `/opt/hermes/` | イメージのエントリーポイントと `hermes` shim | マウントされた `/opt/data/` |
| Termux APT | `$PREFIX/lib/hermes-agent/` | `$PREFIX/bin/` 内のシンボリックリンク | `~/.hermes/` |

`HERMES_HOME` はユーザーデータの場所を選択します。POSIX スクリプトの `--dir` は、ソース
チェックアウトの場所を独立して選択します。Windows では `-HermesHome` と `-InstallDir` を使用します。
POSIX スクリプトを root として実行しても、FHS レイアウトが自動的に選択されることはありません:
明示的なソースパスを指定しない限り、root のホームが使用されます。

PM のツールストアと、インストールごとの Python 世代は、それぞれ別のライフタイムを持ちます。
それらの場所については[パッケージ管理](../reference/package-management.md)を参照してください。
アプリケーションのインストールを修復するためにデータルートを削除しないでください。

### インストール後

シェルを再読み込みしてチャットを開始します:

```bash
source ~/.bashrc   # or: source ~/.zshrc
hermes             # Start chatting!
```

後で個々の設定を再構成するには、専用のコマンドを使います:

```bash
hermes model          # Choose your LLM provider and model
hermes tools          # Configure which tools are enabled
hermes gateway setup  # Set up messaging platforms
hermes config set     # Set individual config values
hermes config get     # Inspect individual config values
hermes setup          # Or run the full setup wizard to configure everything at once
```

:::tip[最速の方法: Nous Portal]
1 つのサブスクリプションで、300 以上のモデルと [Tool Gateway](../user-guide/features/tool-gateway.mdx)（Web 検索、画像生成、TTS、クラウドブラウザ）が利用できます。ツールごとのキーのやりくりは不要です:

```bash
hermes setup --portal
```

この 1 つのコマンドで、ログイン、Nous のプロバイダー設定、Tool Gateway の有効化が行われます。
:::

:::tip[すでに別のマシンで Hermes を動かしていますか？]
セットアップを一から作り直す必要はありません。`hermes import` で完全なバックアップを復元するか（[Hermes を別のマシンにエクスポートする](../reference/faq.md#exporting-hermes-to-another-machine)を参照）、`hermes profile import` で単一のエージェントを移行してください（[単一のエージェントを別のマシンに移動する](../reference/faq.md#moving-a-single-profile-to-another-machine)を参照）。エージェントのエクスポートは設計上認証情報を含まないため、エクスポートだけでは完全なバックアップにならない点に注意してください。どちらを使うべきかは [`hermes backup` と `hermes profile export` の違い](../reference/faq.md#hermes-backup-vs-hermes-profile-export)で説明しています。
:::

---

## 前提条件

POSIX ソーススクリプトには、Git、curl、tar、SHA-256 ユーティリティが必要です。
Windows では、Git がない場合、バージョン固定の Git for Windows アーカイブをブートストラップできます。
スクリプトは常に検証済みの固定バージョンの uv をダウンロードします。PATH 上にすでにある uv が使われることはありません。

現在のファーストパーティのインストールは **Python 3.14** で動作します。`pyproject.toml` の
より広い `>=3.11,<3.15` という範囲は、古い Python のインストールが、PM によって 3.14 に
切り替えられる前にアップデーターを実行できるようにするためのものです。3.11〜3.13 での現在の
ランタイムサポートを約束するものではありません。PM は管理対象ツールのバージョンを
`pm/lock.json` から選択します。任意のシステムの Node バージョンをインストール済み
ランタイムとして採用することはありません。

ソースビルドには、ネイティブコンパイラーとプラットフォームの開発ライブラリが必要になる場合があります。
ソースから Electron をビルドする場合は、Node ネイティブモジュールの要件が加わります。これらの
ビルド前提条件は、完全なデスクトップパッケージのインストールには適用されません。
Linux の Chromium には、ディストリビューションが提供するシステムライブラリも必要です。

glibc Linux では、管理対象の Node.js が `libatomic.so.1` にリンクしますが、最小構成の
Debian、Ubuntu、RHEL 系のイメージにはこれが含まれていません。ライブラリが
見つからない場合、インストーラーと `hermes update` はディストリビューションのパッケージ
（apt と zypper では `libatomic1`、dnf/yum と apk では `libatomic`、pacman では `gcc-libs`）
をインストールします。root の場合はパッケージマネージャーを直接実行し、それ以外の場合は
`sudo -n` として実行します。対話的な実行では、依存関係をインストールする前に sudo パスワードを
1 回だけ尋ねます。`--non-interactive` の実行では、入力を求めることはありません。
インストールを実行できない場合、エラーには見つかったパッケージマネージャー向けの正確なコマンドが示されます。

:::tip[Nix ユーザー]
Nix は**明示的にサポートされるインストール経路ではなくなりました**（ベストエフォートのみ）。すでに Nix を使っている場合（NixOS、macOS、または Linux 上で）、Nix flake、宣言的な NixOS モジュール、オプションのコンテナモードを備えた専用のセットアップ経路があります。**[Nix と NixOS のセットアップ](./nix-setup.md)** ガイドを参照してください。
:::

---

## 手動 / 開発者向けインストール

ソースチェックアウトの場合は、まず
[PM 開発者ワークフロー](../reference/package-management.md#developer-workflow)から始めてください。
アクティベーション、日常的なコマンド、依存関係の更新、現在のブートストラップの制限について説明しています。
[開発セットアップ](../developer-guide/contributing.md#development-setup)では、別途のテスト環境とチェックについて説明しています。

---

## sudo なし / システムサービスユーザーでのインストール

ソースインストーラーは、想定するサービスユーザーとして実行してください。そのホーム、ツールストア、
設定、ランチャーは、そのユーザーが所有している必要があります。

1. 管理者として、ソースビルドの前提条件と、Chromium が必要とする Linux
   ライブラリ（サービスがローカルでブラウジングする場合のみ）をインストールします。
2. サービスユーザーとして、通常のインストーラーを実行します:

   ```bash
   curl -fsSL https://hermesagent.com/install.sh | bash
   ```

3. 実際のランチャーディレクトリを、サービスユーザーのシェル環境に追加します:

   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   ```

4. そのアカウントから `hermes doctor` を実行します。ハードコードされた
   `venv/bin/hermes` パスではなく、インストールされたラッパーを使用してください。
5. ログアウト後も存続する必要がある Linux のユーザーサービスの場合、`hermes gateway install` は最初に root 以外での `loginctl enable-linger` を自動的に試みます。システムが root 以外による lingering を拒否する場合は、管理者として一度だけ有効にします:

   ```bash
   sudo loginctl enable-linger SERVICE_USER
   ```

現在のソースインストーラーは、Playwright の `--with-deps` ステップを実行しません。
Node.js の `libatomic`（前提条件を参照）を除き、システムパッケージはインストールしません。
PM はツールのバイナリを管理し、システムライブラリは管理者が用意します。sudo を持たない
サービスユーザーには、管理者に実行を依頼するための正確な `libatomic` コマンドが表示されます。
[ブラウザ自動化](../user-guide/features/browser.md)と
[メッセージングゲートウェイ](../user-guide/messaging/index.md)を参照してください。

---

## トラブルシューティング

| 問題 | 解決策 |
|---------|----------|
| `hermes: command not found` | シェルを再読み込み（`source ~/.bashrc`）するか、PATH を確認 |
| `API key not set` | `hermes model` を実行してプロバイダーを設定するか、`hermes config set OPENROUTER_API_KEY your_key` を実行 |
| アップデート後に設定が見つからない | `hermes config check` を実行してから `hermes config migrate` を実行 |

さらなる診断には `hermes doctor` を実行してください。何が不足していてどう修正すればよいかを正確に教えてくれます。

### シンボリックリンクされたホームディレクトリと外部ストレージ

Hermes は、シンボリックリンクされた `HERMES_HOME` と、`hooks`、`skills`、`sessions`、`logs` を含む
シンボリックリンクされたホームのサブディレクトリをサポートしています。ホームの初期化中、
既存のディレクトリリンクは保持され、リンクされたディレクトリ（および `logs/curator` などの子孫）の
パーミッションは、その所有者に委ねられます。

リンク先が存在しない、アクセスできない、またはディレクトリではない場合、初期化は
パスとリンク先を示すストレージエラーで停止します。Hermes はリンクを置き換えたり、存在しないリンク先を
作成したりは**しません**: そうすると、外部ボリュームや NAS ボリュームがアンマウントされている間に、
データがローカルディスクに書き込まれてしまう可能性があるためです。報告されたリンクを確認し、
マウントを復元するかリンク先を修正し、アクセス権限を確認してから再試行してください。意図的に新しい
dotfiles のリンク先を作る場合は、目的のストレージが利用可能であることを確認してから、自分で作成してください。

`hermes doctor` は、これらの失敗を無効な YAML ではなく、ストレージの問題として報告します。
既存の `config.yaml` はそのままにしてください。利用できないディレクトリの修復方法は `hermes setup` の実行ではありません。
これはディレクトリの可用性チェックであり、マウントの監視ではありません:
既存のディレクトリがあっても、目的のボリュームがマウントされていることは確認できません。

## インストール方法の自動検出

アップデートの担当は、データホームだけでなく、実行中のインストールによって決まります。
ソースチェックアウトは、管理された Git アップデート経路を使用します。デスクトップバンドル、Docker、
Nix、Termux パッケージは、それぞれのパッケージ所有者のアップデート機構を維持します。
`hermes doctor` はインストールの出所を報告します。パッケージが所有するファイルを変更する前に、
[アップデートとアンインストール](./updating.md)を参照してください。

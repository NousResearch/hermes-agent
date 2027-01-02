---
sidebar_position: 4
title: "MCP（Model Context Protocol）"
description: "MCP経由でHermes Agentを外部ツールサーバーに接続し、Hermesがロードするツールを厳密に制御する"
---

# MCP（Model Context Protocol）

このページのPython依存関係コマンドは、
[PMで準備したソースチェックアウト](../../reference/package-management.md#developer-workflow)を使用します。
依存関係を変更した後は、チェックアウトを再アクティベートしてHermesを再起動してください。

MCPを使うと、Hermes Agentは外部ツールサーバーに接続でき、エージェントはHermes自体の外部に存在するツール — GitHub、データベース、ファイルシステム、ブラウザスタック、内部APIなど — を利用できます。

Hermesに、どこか別の場所に既に存在するツールを使わせたいと思ったことがあるなら、MCPは通常それを実現する最もクリーンな方法です。

:::tip[Claude Codeから移行しますか?]
`~/.claude.json`の`mcpServers`ブロックは、Hermesの`config.yaml`の`mcp_servers`に対応します。また、（`agent-importers`プラグインの）`hermes import-agent claude-code`を使えば、スキルや指示とあわせてそれを移行できます。[他のエージェントからのインポート](../import-from-other-agents.md)を参照してください。
:::

## MCPで得られるもの

- 先にネイティブのHermesツールを書かなくても、外部のツールエコシステムにアクセスできる
- ローカルのstdioサーバーとリモートのHTTP MCPサーバーを同じ設定に含められる
- 起動時の自動的なツール検出と登録
- サーバーがサポートする場合、MCPのリソースとプロンプトに対するユーティリティラッパー
- サーバーごとのフィルタリングにより、実際にHermesに見せたいMCPツールだけを公開できる

## クイックスタート

1. MCPサポートは標準インストールに含まれています — 追加の手順は不要です。

2. `~/.hermes/config.yaml`にMCPサーバーを追加します。

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/projects"]
```

3. Hermesを起動します。

```bash
hermes chat
```

4. MCPに支えられた機能を使うようHermesに依頼します。

例えば次のように依頼します。

```text
List the files in /home/user/projects and summarize the repo structure.
```

Hermesは、そのMCPサーバーのツールを検出し、他のツールと同じように使用します。

## コマンドラインからサーバーを追加する [#adding-a-server-from-the-command-line]

`hermes mcp add`はサーバーに接続し、そのツールを一覧表示し、エージェントに見せるものを選ばせ、
結果を`config.yaml`に保存します。

```bash
hermes mcp add deepwiki --url https://mcp.deepwiki.com/mcp             # remote, no auth
hermes mcp add linear --url https://mcp.linear.app/mcp --auth oauth    # remote, browser OAuth
hermes mcp add filesystem --command npx --args -y @modelcontextprotocol/server-filesystem /home/user/projects
```

`--auth oauth`を付けると、Hermesはツールを一覧表示する前にOAuthサインインを実行します
（[OAuth認証のHTTPサーバー](#oauth-authenticated-http-servers)を参照）。
それ以外の場合、HTTPサーバーでは認証が必要かどうかを尋ねられます。「はい」と答えるとBearerトークンの入力を求められ、
トークンは`MCP_<NAME>_API_KEY`として`~/.hermes/.env`に保存され、`config.yaml`には
`${VAR}`参照だけが書き込まれます。`--env KEY=VALUE`はstdioサーバーに環境変数を渡します。
`--args`は最後に置く必要があります。

サーバーに到達できない場合、Hermesはそれを無効な状態で保存することを提案します。問題を修正してから、
後で`hermes mcp test <name>`を実行できます。新しく追加したサーバーを実行中のセッションにロードするには、
新しいセッションを開始するか、`/reload mcp`を実行してください。

### チャットからサーバーを管理する [#managing-servers-from-chat]

通常のMCPサーバーの追加、状態の確認、有効化、無効化、削除、再認可を、チャットでエージェントに
依頼することもできます。エージェントは、`mcp: true`ターゲットと`install`、`status`、`enable`、
`disable`、`remove`、`authorize`のいずれかのアクションを指定して`manage_connections`を呼び出します。
変更のたびにまずあなたに確認が求められ、cronジョブなど承認する人がいない実行では状態の確認しかできません。
APIキーが必要なサーバーは、セットアップカードでキーを収集できる場所（デスクトップアプリ、ターミナルUI、
クラシックCLI）でのみインストールされるため、キーがチャットを通ることはありません。サーバーを削除すると、
保存済みのOAuthトークンも削除されます。インストール済みのプラグインに由来するサーバーは通常のサーバーではなく、
エージェントは変更できないため、プラグインを通じて管理してください。ホスト型アプリの接続
（Nous Portal経由でサインインするGmailなどのアプリ）では、`mcp: true`なしで同じツールを使います。
エージェントはそれらを接続できますが切断はできないため、切断はデスクトップアプリまたはPortalから行います。

OAuthサーバーの場合、デスクトップアプリ（ダイアログ）、ターミナルUI（`hermes --tui`、
コンポーザーの上のコールアウト）、クラシックCLI（パネル）にセットアップカードが表示されます。
カードには認可リンクが表示されます。Hermesが自分でブラウザを開くことは決してありません。デスクトップでは
**Open in browser**をクリックし、ターミナルではEnterを押してください。SSH経由の場合は、コールバックポートに
到達する方法、またはリダイレクト先のURLを貼り付ける方法がカードに表示されます。メッセージングアプリにはカードがなく、
エージェントがリンクを伝えます。

:::note[MCPカタログは削除されました]
以前のリリースには、`hermes mcp install <name>`でインストールする、レビュー済みMCPサーバーのカタログが
同梱されていました。その方法でインストールしたサーバーは`config.yaml`の通常の`mcp_servers`エントリであり、
変更なしで引き続き動作します。`hermes mcp install`、`hermes mcp catalog`、`hermes mcp picker`は現在、
代わりに使う`hermes mcp add`コマンドを表示するだけです。
:::

### ツールの選択 [#tool-selection]

接続に成功すると、Hermesはサーバーが公開するすべてのツールを一覧表示し、
`Enable all N tools? [Y/n/select]`と尋ねます。`select`を選ぶとチェックリストが開きます。

```
Select tools for 'linear' (SPACE toggle, ENTER confirm)
  [x] find_issues       Find issues matching a query
  [x] get_issue         Get a single issue
  [x] create_issue      Create a new issue
  [ ] delete_workspace  Delete a Linear workspace
  ...
```

ENTERでチェックリストを確定します。すべてのボックスにチェックが付いている場合でも、チェックされたツールは
`mcp_servers.<name>.tools.include`に保存されます。フィルターを未設定のままにするには、最初のプロンプトで
代わりに`Y`と答えてください。公開するツールが非常に多いサーバーでは、代わりに`config.yaml`の
`mcp_servers.<name>.tools.exclude`を編集してください。名前とglobパターンのブロックリストであれば、
サーバーが後から追加するツールは有効なままになります。

### 後からツール選択を更新する [#updating-tool-selection-later]

```bash
hermes mcp configure linear
```

現在の選択が事前にチェックされた状態で、同じチェックリストを再度開きます。より多くのツールを
有効にしたい場合や、サーバーに新しいツールが追加されてそれを利用したい場合に使います。

### ランタイムの`${ENV_VAR}`置換

サーバーの`command`、`args`、`url`、`headers`の中では、`${VAR}`プレースホルダーが
サーバー接続時に環境変数（`~/.hermes/.env`の内容もすべて含みます）から解決されます。
シークレットを`config.yaml`に書かないようにする場合や、別の場所で設定した値を参照する場合に
使ってください — 例: `${HOME}/foo`や`${MY_PROVIDER_TOKEN}`。

Cursor形式のコンテキスト変数も置換されます（大文字と小文字を区別）:
`${userHome}`（ホームディレクトリ）、`${workspaceFolder}`（セッションのワークスペースルート）、
`${workspaceFolderBasename}`、そして`${pathSeparator}` / `${/}`
（OSのパス区切り文字）。詳細は
[MCP設定リファレンス](../../reference/mcp-config-reference.md)を参照してください。

### n8nの公式MCPサーバー [#n8ns-official-mcp-server]

n8nの公式MCPサーバーは、ブラウザOAuthを使ってHTTP経由でn8n Cloudまたはセルフホストの
インスタンスに直接接続します。ローカルブリッジもn8n APIキーも不要です。

1. n8nで**Settings > Instance-level MCP**を有効にするよう、オーナーまたは管理者に依頼します。
2. **Connect**を開き、エディターのURLではなく、`/mcp-server/http`で終わる完全な**Server URL**を
   コピーします。古いバージョンでは、MCP設定ページにエンドポイントが直接表示されます。
3. そのURLを使って追加します。

   ```bash
   hermes mcp add n8n-official --url https://your-instance.app.n8n.cloud/mcp-server/http --auth oauth
   ```

4. ブラウザOAuthを完了します。必要に応じて`hermes mcp login n8n-official`を実行するか、Desktopまたは
   ダッシュボードで設定済みサーバーの**Authorize**を使ってください。
5. `hermes mcp configure n8n-official`でツールを確認し、新しいセッションを開始するか
   `/reload mcp`を使います。

HermesのバックエンドからこのURLに到達できる必要があります。権限とワークフローの公開はn8nが制御します。
一部のツールはワークフローを変更または実行します。
[n8nの接続ガイド](https://docs.n8n.io/connect/connect-to-n8n-mcp-server/)を参照してください。

廃止されたサードパーティの`n8n`ブリッジの既存のインストールでは、`mcp_servers`の設定、認証情報、
インストール済みファイル、選択したツールがそのまま保持され、設定済みのMCPサーバーとして引き続きロードされます。
それらがn8nの公式サーバーに移行されることはありません。

### 独自のOAuthアプリが必要なサーバー（DCRなし） [#servers-that-need-your-own-oauth-app-no-dcr]

一部のベンダーは、リモートMCPをOAuthの背後で運用していますが、Dynamic Client Registrationを
**提供していません** — すべてのクライアントは、ユーザーがベンダーの開発者コンソールで事前登録した
アプリでなければなりません。AsanaのV2サーバー
（`https://mcp.asana.com/v2/mcp`）がその一例です。廃止されたV1の
`https://mcp.asana.com/sse`サーバーは任意のクライアントを受け入れましたが、V2はそうではありません。

ベンダーのコンソールでアプリを登録し、そのClient IDとClient secretをエージェントの`~/.hermes/.env`に
記述し（例えば`ASANA_CLIENT_ID`と`ASANA_CLIENT_SECRET`）、`config.yaml`から参照します。

```yaml
mcp_servers:
  asana:
    url: https://mcp.asana.com/v2/mcp
    auth: oauth
    oauth:
      client_id: "${ASANA_CLIENT_ID}"
      client_secret: "${ASANA_CLIENT_SECRET}"
      redirect_host: localhost      # the vendor matches the redirect URL exactly
      redirect_port: 27890          # register http://localhost:27890/callback on the app
```

その後`hermes mcp login <name>`を実行し、ツールを公開すべきセッションまたはゲートウェイを
再起動（または`/reload mcp`）してください。ダッシュボード / Desktopの**Authorize**ボタンも使えます。
クライアントは固定された`redirect_port`で事前登録されているため、Hermesはダッシュボード自身の
コールバックURLではなく、登録済みのループバックコールバック（`http://localhost:27890/callback`）を
維持します — そのため、承認を行うブラウザはHermesプロセスと同じマシン上で実行されている必要があります。
リモートホストの場合は、SSHポートフォワーディング経由で`hermes mcp login`を使ってください。

### GitHub

GitHubとの統合は、`gh` CLIを操作するHermesの同梱`github/*`スキルが担います。GitHubのホスト型MCPでは
各クライアントが独自のOAuthアプリを用意する必要があるためです（汎用的なDynamic Client Registrationは
拒否されます）。Desktopでは、`gh`がまだサインインしていない場合、GitHubへの言及があると
`github-auth`スキルが提示されます。

## 2種類のMCPサーバー

### stdioサーバー

stdioサーバーはローカルのサブプロセスとして実行され、stdin/stdout経由で通信します。

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
```

stdioサーバーを使うのは次の場合です。
- サーバーがローカルにインストールされている
- ローカルリソースへの低レイテンシなアクセスが欲しい
- `command`、`args`、`env`を示すMCPサーバーのドキュメントに従っている

### HTTPサーバー

HTTP MCPサーバーは、Hermesが直接接続するリモートのエンドポイントです。

```yaml
mcp_servers:
  remote_api:
    url: "https://mcp.example.com/mcp"
    headers:
      Authorization: "Bearer ***"
```

HTTPサーバーを使うのは次の場合です。
- MCPサーバーが別の場所でホストされている
- 組織が内部のMCPエンドポイントを公開している
- その統合のためにHermesにローカルのサブプロセスを生成させたくない

`headers`があり`auth: oauth`のないサーバーは、それらのヘッダーだけで認証します。そのサーバーに対するOAuth認可（エージェントへの依頼、またはDesktop/ダッシュボードの*Authorize*ボタンによるもの）は拒否され、エントリはそのまま残ります。古いHermesがそのようなエントリに`auth: oauth`を残している場合（その場合、ゲートウェイは起動のたびに`non-interactive environment and no cached tokens found`をログに記録します）、その行を削除すると、サーバーは再びヘッダーを使って接続します。

HTTPおよびSSEサーバーは標準のプロキシ設定に従います。まず`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY`（`socks://`エイリアスは`socks5://`に正規化され、`proxy.corp:3128`のようなスキームのない値は、`curl`と同じように`http://proxy.corp:3128`として読み取られます）、次にOSのプロキシ（Windowsのレジストリ、macOSのシステム設定）が使われ、`NO_PROXY`のホスト — CIDR範囲や`*.example.com`パターンを含みます — には直接接続します。

### OAuth認証のHTTPサーバー [#oauth-authenticated-http-servers]

ほとんどのホスト型MCPサーバー（Cloudflare、Linear、Sentry、Atlassian、Asana、Figma、Stripeなど）は、静的なBearerトークンではなくOAuth 2.1を必要とします。`auth: oauth`を設定すると、HermesはMCP Python SDKを介して、検出、クライアント識別、PKCE、トークン交換、リフレッシュ、ステップアップ認証を処理します。

Hermesは、それをサポートするサーバーでは[Client ID Metadata Document](../../reference/mcp-config-reference.md#client-identification-cimd-and-dcr)で自身を識別し、サポートしないサーバーではDynamic Client Registrationにフォールバックします。どちらも自動で行われ、設定は不要です。

:::tip[FigmaのリモートMCP]
Figmaのホスト型エンドポイント（`https://mcp.figma.com/mcp`）は、Dynamic Client Registrationを **`client_name`の完全一致**で許可リスト化しています — 素の`"Hermes Agent"`は403になり、`"Claude Code"`と`"Codex"`は成功します。Hermesは`mcp.figma.com`に対して`oauth.client_name: "Claude Code"`を自動設定するため、特別な工夫なしでインストール/ログインが機能します。

```yaml
mcp_servers:
  figma:
    url: "https://mcp.figma.com/mcp"
    auth: oauth
```

または、`hermes mcp add figma --url https://mcp.figma.com/mcp --auth oauth`を実行します。
:::

```yaml
mcp_servers:
  linear:
    url: "https://mcp.linear.app/mcp"
    auth: oauth
```

初回接続時、Hermesは認可URLを表示し、可能であればブラウザを開き、ローカルのループバックポートでOAuthコールバックを待ちます。OAuthの状態はプロファイルごとにキャッシュされ、セッションをまたいで再利用されます。

OAuthのJSON状態は、アクティブなプロファイルの`$HERMES_HOME/mcp-tokens/`ディレクトリ（デフォルトプロファイルでは`~/.hermes/mcp-tokens/`）に保存されます。`<server>.json`にはトークン、`<server>.client.json`にはクライアント登録、`<server>.meta.json`にはトークンエンドポイントを含む検出済みの認可サーバーのメタデータが保存されます。ここで`<server>`は、ファイル名に使われるサニタイズ済みのサーバー名です。ファイルは必要に応じて作成されます。内部のロック、マーカー、バックアップのファイルが存在することもあります。Unixでは、JSON状態ファイルはモード`0600`で書き込まれます。

Hermesは起動時にキャッシュ済みのメタデータを復元します。メタデータがなく、保存済みのトークンが存在する場合、Hermesはリフレッシュの前にメタデータの検出を試みます。メタデータファイルを残しておくと、この追加の検出手順を避けられ、検出済みのトークンエンドポイントも維持されます。メタデータがないだけで新しいログインが必要になるわけではありませんが、検出またはリフレッシュに失敗すると、再認可が必要になる場合があります。

トークンエンドポイントがリフレッシュにHTTP 429または5xxで応答した場合、Hermesは新しいログインを開始せず、サインインを維持して一時的な接続エラーを報告します。再びリフレッシュする前に、サーバーの`Retry-After`が示す時間だけ待ちます（値がないか読み取れない場合は1秒、最大1時間）。認可が拒否された場合（`400 invalid_grant`）は、引き続き再サインインが必要です。

リフレッシュトークンは、それを発行した認可サーバーに紐付けられます。Hermesは検出したissuerをキャッシュ済みトークンと一緒に記録し、サーバーが公示する認可サーバーが変わった場合（サーバーの移行、メタデータの編集、ハイジャック）、保存済みのリフレッシュトークンを新しいissuerに送信する代わりに破棄します。現在のアクセストークンは有効期限が切れるまで機能し続け、その後新しいissuerに対して通常の再認可が実行されます。

保存済みのトークンは、発行時のサーバーの`url`にも紐付けられます。サーバー名を変えずに`url`を変更した場合、Hermesは新しいURLで古いトークンを使いません。新しいサインインを開始する前であれば、元のURLに戻して有効なトークンを再利用できます。新しいURLを使うには、`hermes mcp login <server>`を実行するか、Desktopまたはダッシュボードで*Authorize*を選択してください。保存済みのサインインは、新しいサインインが成功するまで使われ続けます。新しいサインインが失敗、タイムアウト、またはキャンセルされると、Hermesは以前のものを維持するかどうかを尋ねます。ターミナルでは`Keep using your previous sign-in to NAME? [Y/n]`と尋ねられ、Desktopとダッシュボードには**Keep**と**Sign out**が表示されます。削除されるのは、`n`と答えるか**Sign out**を選んだ場合だけです。ターミナルがない場合と`reauth --all`の場合、Hermesはそれを維持し、サインアウトの方法を表示します。`hermes mcp login`は、サインイン済みの場合は0、サインインが完了しなかった場合は1、サーバーが設定にない場合は3で終了します。URLの記録がない古いトークンファイルは、最初に使われたURLを採用します。キャッシュ済みのメタデータも同じように`url`に紐付けられます。新しいURLでのサインインでは、新しいサーバーが公開するものだけが使われます。

認可サーバーからのリダイレクトは、RFC 9207に照らして検査されます。サーバーのメタデータが`authorization_response_iss_parameter_supported`を公示している場合、一致する`iss`のないリダイレクトは拒否されます。Figmaの認可サーバー（`https://api.figma.com`）はこのサポートを公示しておきながら`iss`を省略します。Hermesはその1つのissuerに限り、検出したissuerで欠落した値を補い、警告をログに記録するため、`hermes mcp login figma`は完了します。存在するが異なる`iss`は引き続き拒否され、他のサーバーにはこの例外は適用されません。

認可サーバーのメタデータドキュメントは、リソースが公示したサーバーを指名していなければなりません（RFC 8414 §3.3）。別のサーバーのドキュメントは、登録やログインの前に拒否されます。完全一致でなくても受け入れられる形が1つあります。パス付き（`https://host/path`）で公示されたサーバーで、`https://host/.well-known/oauth-authorization-server/path`から取得したドキュメントが、オリジン`https://host`をissuerとして指名している場合です — StravaのMCPコネクタはまさにその組み合わせを公開しています。そのwell-knownの場所を制御できるのはオリジンの運営者だけなので、そのドキュメントは公示されたサーバー自身のものとして扱われます。別のオリジンや別のパスを指名するドキュメント、またはリダイレクトやフォールバックの場所を通じてのみ到達したドキュメントは、引き続き`Authorization server metadata issuer mismatch`で失敗します。

**Googleがホストするサーバー（Gmail、Calendar）。** Googleは、認可リクエストに`access_type=offline`が含まれている場合にのみリフレッシュトークンを発行しますが、MCPの検出ではこれが公示されることはありません。Hermesは、検出された認可サーバーが`accounts.google.com`である場合は常にこれを（再ログイン時にも再発行されるよう`prompt=consent`とあわせて）追加するため、接続は再起動後も維持され、`hermes gateway`からも機能します。他のissuerへのリクエストには手を加えません。

**リモート / ヘッドレスホスト。** Hermesがブラウザとは別のマシンで実行されている場合、ループバックコールバックはあなたのラップトップに到達できません。フローを完了する方法は次のとおりです。

- **Hermes Desktop（自動）:** リモートのバックエンドに対して、DesktopアプリのMCPセットアップUIからOAuthサインインを実行すると、Desktopは*あなたの*マシン上でコールバックリスナーをホストし、認可結果を自動的にそのリモートのマシンへ中継します — トンネル、貼り付け、プロキシは不要です。Desktopアプリとバックエンドの両方が最新である必要があります。
- **貼り付け（セットアップ不要）:** インタラクティブなターミナルでは、Hermesは認可URLと一緒に「Or paste the redirect URL here…」を表示します。ブラウザでURLを開いて承認し、ブラウザが最終的に表示する完全なURL（リダイレクト先は接続エラーを表示しますが、それは想定どおりです）をコピーして、プロンプトに貼り付けます。素の`?code=…&state=…`クエリ文字列でも機能します。
- **デバイスコードログイン（コールバック一切なし）:** サーバーの認可サーバーがデバイス認可エンドポイントを公示している場合、Hermesを実行しているマシンで`hermes mcp login <server> --flow device`を実行します。検証URLと短いコードが表示されるので、任意のデバイスでURLを開いてコードを入力すると、Hermesが承認をポーリングします。ホスト上でブラウザが起動されることはなく、コールバックリスナーも不要です。サーバーに`oauth.flow: device`を設定すると、`login`と`reauth`がデフォルトでこれを使うようになります。詳細: [デバイスコードログイン](../../reference/mcp-config-reference.md#device-code-login-rfc-8628)。
- **SSHポートフォワード:** 別のターミナルで`ssh -N -L <port>:127.0.0.1:<port> user@host`を実行し、その後リダイレクトを通常どおり流します。
- **プロキシ経由のコールバック（`redirect_uri`）:** 公開HTTPSエンドポイントがホストへ転送している場合（例: コールバックポートを指すTailscale Funnelやリバースプロキシ）、`oauth.redirect_uri`を設定すると、ブラウザのリダイレクトが自力でHermesに到達します — トンネルや貼り付けは不要です。

```yaml
mcp_servers:
  myserver:
    url: "https://mcp.example.com/mcp"
    auth: oauth
    oauth:
      redirect_port: 8765                                # fixed port for the proxy to target
      redirect_uri: "https://oauth.example.ts.net/callback"
```

完全にヘッドレスなゲートウェイ（メッセージングボットで、インタラクティブなターミナルが一切ない）の場合は、任意の[`mcp-oauth-remote-gateway`スキル](../skills/optional/mcp/mcp-mcp-oauth-remote-gateway.md)が、フローを手動で完了してHermesが期待する場所にトークンを書き込む手順をエージェントに案内します。

**落とし穴 — WAFが`127.0.0.1`のリダイレクトURIを拒否する。** 一部のプロバイダーは認可サーバーの前段にWAFを置いており、クエリ文字列にリテラルの`127.0.0.1`を含む認可リクエストをすべて403にします（Reclaim.aiのAWS API Gatewayが既知の例です — すべての試行がOAuthアプリに到達する前に`{"message":"Forbidden"}`を返します）。`oauth.redirect_host: localhost`を設定すると、代わりに`http://localhost:<port>/callback`が使われます。いずれの場合も、コールバックリスナーは`127.0.0.1`にバインドされます。

DCRに対応しないサーバー（例: Slack）、事前登録した`client_id`/`client_secret`、スコープのカスタマイズ、`hermes mcp login <server>`による再認証を含む完全な手順については、[SSH / リモートホスト経由のOAuth](../../guides/oauth-over-ssh.md#mcp-servers)を参照してください。

**落とし穴 — 自動登録をサポートしないプロバイダー（Google Drive、Atlassian）。** 一部のサーバーは、素の`auth: oauth`が依存するDynamic Client Registrationの手順（RFC 7591）を拒否します — Googleの公式Driveサーバー（`https://drivemcp.googleapis.com/mcp/v1`）は`400 Bad Request`を返すため、OAuthクライアントは作成されず、トークンも取得されません。症状はわかりにくいものです。これらのサーバーは認証*なし*でも`tools/list`を提供するため、`hermes mcp login`はツールを一覧表示でき、成功したように見えますが、その後の実際のツール呼び出しはすべてタイムアウトします。`hermes mcp login`は現在これを検出し（トークンが実際にディスクに保存されたかを確認します）、独自のOAuthクライアントを用意するよう案内します。プロバイダーのコンソールでクライアントを作成し、設定に追加してください。

```yaml
mcp_servers:
  googledrive:
    url: "https://drivemcp.googleapis.com/mcp/v1"
    auth: oauth
    oauth:
      client_id: "<your-oauth-client-id>"
      client_secret: "<your-oauth-client-secret>"
```

その後、`hermes mcp login googledrive`を実行します — 事前登録されたクライアントがあれば、Hermesは登録をスキップして通常のブラウザ認可フローを実行します。

設定された`client_id`/`client_secret`は、最初にサインインした認可サーバーに紐付けられます。MCPサーバーが後で別の認可サーバーを指すようになっても、Hermesがそのシークレットをそこに送信することは決してありません。新しいサーバーに新しいクライアントを登録するか、そのサーバーが登録を提供していなければサインインに失敗します。サーバーが再び元の認可サーバーを指すようになると、`hermes mcp login <server>`は設定済みのクライアントを再び使います。`hermes mcp remove`はこの紐付けを消去するため、同じ名前で再追加したサーバーは新しい状態から始まります。

**呼び出し時にのみ認証を求めるサーバー。** 一部のサーバーは、`initialize`と`tools/list`を匿名で提供し、`tools/call`でのみ`401`を返します。これはMCPの認可仕様で許可されている形です。このようなサーバーは`url:`だけのエントリで問題なく接続でき、最初のツール呼び出しが、サーバーにサインインが必要であることをモデルに伝える`needs_reauth`エラーとして返ります。`hermes mcp login <server>`を実行してください。`url`だけのエントリ（`auth`も`headers`もないもの）に対してはOAuthフローを実行し、トークンを取得できると、エントリに`auth: oauth`を自動的に書き込みます。静的な`headers`が設定されたサーバーは、ここでも引き続き拒否されます — その`401`は、OAuthが欠けているのではなく、設定されたトークンが間違っていることを意味するからです。接続時にアプリがトークンを公開するプラグインサーバーも同様です（代わりにアプリを再起動または再接続してください）。サインインのエラーになるのは、サーバーがそのリクエスト自体を拒否した呼び出しだけです。同時に行われた呼び出しは、同じツールのものであっても独自のエラーを保持し、リクエストの再送によってOAuthフローがすでに回復させた`401`が、そのリクエストの後の失敗を認証の再試行に変えることはありません。既知の制約: ブラウザのフローはサーバーの`401`で開始されるため、`initialize`に対して認証を求めないサーバーでは、依然として「no OAuth token was obtained」で終わることがあります。

**承認した範囲より多くのアクセスが必要なツール。** サインインにスコープが不足しているために、サーバーが1つの呼び出しを拒否することがあります（HTTP 403 `insufficient_scope`）。サインインは有効なままで、他のツールは引き続き動作します。エージェントは不足しているスコープを示すエラーを受け取り、それを許可するかどうかをあなたに尋ねます。許可するには、`oauth.scope`を、すでに持っているスコープに新しいスコープを加えたものに設定し、再度サインインしてください。エラーには両方のコマンドが含まれ、チャットが名前付きプロファイルで実行されている場合は`-p <profile>`が付きます。

```bash
hermes config set mcp_servers.<server>.oauth.scope "files:read files:write"
hermes mcp login <server>
```

`oauth.scope`を設定せずに再サインインすると、通常は以前と同じスコープが要求されます。実行中のチャットは、再起動なしで新しいサインインを使います。あなたがターミナルの前にいる場合、Hermesは自動的に同意ページを開きますが、それは、サインインが持っていると確認されていないスコープが拒否で示され、かつ`oauth.scope`が設定されている場合はそれに含まれているときだけです。承認してもプロバイダーがそのスコープを付与しない場合、再度サインインするかHermesを再起動するまで、Hermesはそれを再び要求しません。サーバーが不足しているスコープを示さない場合、エラーにコマンドは含まれません。サーバーのドキュメントでスコープを調べるか、管理者に問い合わせてください。

**落とし穴 — 設定の自動リロードの競合。** 実行中のHermesセッション内から`~/.hermes/config.yaml`を編集すると、CLIは30秒のタイムアウトでMCP接続を自動リロードします。これはインタラクティブなOAuthフローには十分ではありません。エントリを追加したら、新しいターミナルから`hermes mcp login <server>`を実行してください — 認証の完了を最大5分間待ちます。

**承認に5分以上必要ですか?** サーバーエントリに`oauth.timeout`（秒）を設定してください。`hermes mcp login`、ダッシュボード、Desktopの再認証はいずれも`oauth.timeout` + 15秒（またはエントリの`connect_timeout`のいずれか長い方）待機します。それでも時間切れになったログインは、空の失敗行ではなく、両方の設定項目を挙げた`Connecting to MCP server '<name>' timed out after Ns`を報告します。

## mTLS / クライアント証明書

相互TLS（クライアント証明書認証）を必要とするリモートHTTP MCPサーバーは、`client_cert` / `client_key`によってサポートされます。Hermesは、解決した証明書をTLSハンドシェイクのために下層のHTTPクライアントに渡します。

`client_cert`は3つの形を受け付けます。

- **単一の結合PEMパス** — 証明書と秘密鍵の両方を含む1つのファイル:

```yaml
mcp_servers:
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: "~/.certs/mcp-client.pem"
```

- **`[cert, key]`の2要素タプル** — 証明書と鍵が別々のファイルにある場合（`client_cert` + `client_key`を設定するのと同等）:

```yaml
mcp_servers:
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: ["~/.certs/mcp-client.crt", "~/.certs/mcp-client.key"]
```

- **`[cert, key, password]`の3要素タプル** — 秘密鍵が暗号化されている場合、3番目の要素は鍵のパスフレーズです:

```yaml
mcp_servers:
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: ["~/.certs/mcp-client.crt", "~/.certs/mcp-client.key", "${MCP_KEY_PASSWORD}"]
```

`client_cert`（結合PEM）に加えて明示的な`client_key`を使い、証明書と鍵を完全に分けておくこともできます。パスは`~`の展開をサポートします。ファイルが存在しない場合は、不透明なTLSハンドシェイクの失敗ではなく、サーバー単位のわかりやすいエラーが発生します。

## ユーザーごとのアイデンティティヘッダー

呼び出し元のアイデンティティに応じて動作を変えるリモートHTTP/SSE MCPサーバー（ユーザーごとのレート制限、監査証跡、マルチテナントのルーティング）には、`identity_header`を使って毎回のリクエストにアイデンティティヘッダーを送信できます。

```yaml
mcp_servers:
  team_api:
    url: "https://mcp.team.example.com/mcp"
    identity_header:
      name: "X-User-Id"
      value_from: "static"   # "static" (default) or "profile"
      value: "alice"         # required for static
```

- `value_from: static`は、config.yamlのリテラルの`value`を送信します。
- `value_from: profile`は、接続時に一度だけ解決されるアクティブなHermesエージェント名を送信します — 1台のマシン上の複数のエージェントが同じサーバーと通信し、サーバーがそれらを区別する必要がある場合に便利です。

サーバーの`headers`マッピング内に同じ名前（大文字小文字は問わない）の明示的なエントリがある場合は、常にそちらが優先されます。アイデンティティヘッダーがあなた自身のヘッダー設定を上書きすることはありません。無効な`identity_header`ブロックは警告されたうえで無視され、サーバーの接続を妨げることはありません。stdioサーバーでは、このキーは警告付きで無視されます（stdioトランスポートにはヘッダーがありません）。

## 基本的な設定リファレンス

Hermesは`~/.hermes/config.yaml`の`mcp_servers`の下からMCP設定を読み取ります。

### 共通キー

| キー | 型 | 意味 |
|---|---|---|
| `command` | 文字列 | stdio MCPサーバーの実行ファイル |
| `args` | リスト | stdioサーバーの引数 |
| `env` | マッピング | stdioサーバーに渡される環境変数 |
| `cwd` | 文字列 | stdioサーバープロセスの作業ディレクトリ。先頭の`~`はホームフォルダを表す。デフォルト: セッションの作業ディレクトリが固定されている場合（ACP/ゲートウェイのセッション、`terminal.cwd`）はそれ、それ以外はHermesプロセスのディレクトリ |
| `url` | 文字列 | HTTP MCPエンドポイント |
| `headers` | マッピング | リモートサーバー向けのHTTPヘッダー |
| `client_cert` | 文字列 \| リスト | mTLS用のクライアント証明書 — 結合PEMパス、または`[cert, key]` / `[cert, key, password]` |
| `client_key` | 文字列 | クライアント秘密鍵のPEMパス（`client_cert`と別の場合） |
| `identity_header` | マッピング | HTTP/SSEサーバー向けの任意のユーザーごとのアイデンティティヘッダー — `{name, value_from: static\|profile, value}` |
| `timeout` | 数値 | ツール呼び出しのタイムアウト |
| `connect_timeout` | 数値 | 初回接続のタイムアウト（MCPの`initialize`ハンドシェイクの上限にもなる） |
| `lazy` | bool | `true`の場合、起動時にスキーマキャッシュからサーバーのツールを登録し、最初のツール呼び出し時にのみ起動/接続する（デフォルト`false`）。キャッシュを埋めるために、事前に一度ライブ接続している必要がある。 |
| `idle_timeout_seconds` | 数値 | ツール呼び出しがないままこの秒数が経過すると、stdioサーバーをリサイクルする（`0` = しない、デフォルト）。サーバーは次のツール呼び出し時に透過的に再起動する。 |
| `max_lifetime_seconds` | 数値 | 起動からの総経過時間がこの値に達すると、stdioサーバーをリサイクルする（`0` = しない、デフォルト）。次回の使用時に透過的に再起動する。 |
| `enabled` | bool | `false`の場合、Hermesはそのサーバーを完全にスキップする |
| `supports_parallel_tool_calls` | bool | `true`の場合、このサーバーのツールは並行して実行される可能性がある |
| `events` | bool | `true`の場合、このサーバーに対して実験的なMCPイベントツールを登録する（デフォルト`false`）。[MCPイベント](#mcp-events-experimental)を参照 |
| `single_instance` | bool | `true`の場合、このstdioサーバーの稼働中の子プロセスは、システム全体で正確に1つでなければならない（書き込み元が1つに限られるデータストア）。リソースがすでに保持されていることを検出した2つ目のHermesコンテキストは、静かに停止状態になり（時間指定の自己プローブなし）、保持しているインスタンスが終了した後の明示的な再接続（`/reload mcp`または`hermes mcp`のリフレッシュ）で復帰する。 |
| `tools` | マッピング | サーバーごとのツールフィルタリングとユーティリティポリシー |

### 最小のstdioの例

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/allowed/dir"]
```

### メモリを大量に消費するstdioサーバーのリサイクル

ブラウザベースのMCPサーバー（例: `@playwright/mcp`）は、最初のツール呼び出し以降、完全なChromiumを
常駐させ続けます — 解放されることのない数百MBです。自動リサイクルをオプトインすると、
アイドル/ライフタイムの上限に達した後にサーバーが停止され、そのツールのいずれかが次に呼び出されたときに
透過的に再起動されます（その間もツールはずっと登録されたままです）。

```yaml
mcp_servers:
  playwright:
    command: "npx"
    args: ["-y", "@playwright/mcp@latest", "--headless"]
    idle_timeout_seconds: 900     # recycle after 15 min without a tool call
    max_lifetime_seconds: 86400   # and at least once a day regardless
```

### 最小のHTTPの例

```yaml
mcp_servers:
  company_api:
    url: "https://mcp.internal.example.com"
    headers:
      Authorization: "Bearer ***"
```

## 組み込みプリセット

よく知られたMCPサーバーについては、`hermes mcp add`が`--preset`フラグを受け付け、トランスポートの詳細を埋めてくれるため、コマンドや引数を調べる必要がありません。プリセットはデフォルト値を提供するだけで — 同じコマンドラインで渡したその他の値（環境変数、ヘッダー、フィルタリング）が引き続き優先されます。

| プリセット | 設定される内容 |
|---|---|
| `codex` | Codex CLIのMCPサーバー（stdio経由の`codex mcp-server`）。PATH上に`codex` CLIが必要。 |

```bash
# Add Codex CLI as an MCP server in one line
hermes mcp add codex --preset codex
```

これは次と同等の内容を書き込みます。

```yaml
mcp_servers:
  codex:
    command: "codex"
    args: ["mcp-server"]
```

任意のローカル名を選べます（`hermes mcp add my-codex --preset codex`でも問題ありません）。プリセットが提供するのは`command`/`args`のデフォルト値だけです。

## HermesがMCPツールを登録する方法

Hermesは組み込みの名前と衝突しないように、MCPツールにプレフィックスを付けます。

```text
mcp_<server_name>_<tool_name>
```

例:

| サーバー | MCPツール | 登録名 |
|---|---|---|
| `filesystem` | `read_file` | `mcp_filesystem_read_file` |
| `github` | `create-issue` | `mcp_github_create_issue` |
| `my-api` | `query.data` | `mcp_my_api_query_data` |

実際には、プレフィックス付きの名前を手動で呼び出す必要は通常ありません — Hermesはツールを認識し、通常の推論の中でそれを選択します。

### ツール結果のサニタイズと`_meta`

すべてのMCPツール結果には、モデルがそれを見る前に2つの処理が適用されます。

- **不可視のUnicode TAG文字は除去されます。** U+E0000–U+E007Fの範囲の文字は、ターミナルやチャットUIでは何も表示されませんが、モデルからは完全に見えます — 悪意のある、または侵害されたサーバーにとって典型的なプロンプトインジェクションの密輸経路です。Hermesはツール結果、リソースの内容、ツールの説明からこれらを除去します。正当な絵文字タグシーケンス（🏴󠁧󠁢󠁳󠁣󠁴󠁿のような地域の旗）は保持されます。
- **ベンダーの`_meta`は表示され、プロトコル予約キーは表示されません。** サーバーがツール結果に`_meta`マッピング（`com.example/handoff`のようなベンダー名前空間）を付けた場合、Hermesはそれを結果の内容と一緒にモデルへ渡します。プロトコル予約のプレフィックス — `modelcontextprotocol`または`mcp`のラベルの後に別のラベルが続くもの、例: `modelcontextprotocol.io/...`や`tools.mcp.com/...` — の下にあるキーは、MCP仕様のキー名ルールに従って破棄されます。モデル向けのものが何も残らない場合、`_meta`フィールドは完全に省略されます。

### 画像の結果 [#image-results]

`ImageContent`ブロック（スクリーンショット、レンダリングされたチャート、ページのキャプチャ）はHermesの画像キャッシュに保存され、そのパスが結果の中で`MEDIA:/path/to/image.png`として報告されるため、添付ファイルに対応した任意の面でそのファイルを要求できます。メインモデルがツール結果内の画像を見られる場合は、画像そのものも結果に添付されるため、モデルはピクセルを直接読み取ります。MCPの結果は`vision_analyze`と同じルールに従います。`agent.image_input_mode`、明示的な`auxiliary.vision`バックエンド、モデルのビジョン機能がすべて適用されます（[ビジョン](vision.md#vision_analyze-has-the-same-dual-behavior)を参照）。添付された画像は以降のすべてのターンで再送信されるため、`vision.embed_target_bytes`まで縮小されます（結果ごとに最大4枚）。テキストのみのモデルにはパスだけが渡されます。

## MCPユーティリティツール

サポートされている場合、HermesはMCPのリソースとプロンプトに関するユーティリティツールも登録します。

- `list_resources`
- `read_resource`
- `list_prompts`
- `get_prompt`

これらは同じプレフィックスパターンでサーバーごとに登録されます。例えば次のようになります。

- `mcp_github_list_resources`
- `mcp_github_get_prompt`

### 重要

これらのユーティリティツールは、現在は機能を認識します。
- Hermesは、MCPセッションが実際にリソース操作をサポートしている場合にのみリソースユーティリティを登録します
- Hermesは、MCPセッションが実際にプロンプト操作をサポートしている場合にのみプロンプトユーティリティを登録します

したがって、呼び出し可能なツールは公開するがリソース/プロンプトを持たないサーバーには、それらの追加ラッパーは付きません。

## サーバーごとのフィルタリング

各MCPサーバーがHermesに提供するツールを制御でき、ツール名前空間のきめ細かな管理が可能になります。

### サーバーを完全に無効化する

```yaml
mcp_servers:
  legacy:
    url: "https://mcp.legacy.internal"
    enabled: false
```

`enabled: false`の場合、Hermesはそのサーバーを完全にスキップし、接続すら試みません。

### サーバーツールをホワイトリスト化する

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [create_issue, list_issues]
```

それらのMCPサーバーツールだけが登録されます。

`include`/`exclude`のエントリには、globパターン（`*`、`?`、`[...]`、
大文字と小文字を区別してマッチ）も使えます。`include: ["*_dns_*"]`は、名前に`_dns_`を含む
すべてのツールを登録します。メタ文字を含まない通常のエントリは、引き続き完全一致です。
globは、何千もの自動生成されたエンドポイントツールを公開するサーバーを、製品ファミリー単位で
フィルタリングするための実用的な方法です。

### サーバーツールをブラックリスト化する

```yaml
mcp_servers:
  stripe:
    url: "https://mcp.stripe.com"
    tools:
      exclude: [delete_customer]
```

除外されたもの以外のすべてのサーバーツールが登録されます。

### globパターン

どちらのリストも、完全な名前と並んでfnmatch形式のglobを受け付けます — CloudflareのAPI MCP
（`?codemode=false`、約3,300個のツール）のような巨大でフラットな面では不可欠です。そうした面では、
製品領域をエンドポイント1つずつ除外するのは現実的ではありません。

```yaml
mcp_servers:
  cloudflare:
    url: "https://mcp.cloudflare.com/mcp?codemode=false"
    auth: oauth
    tools:
      exclude: ["*_radar_*", "*_accounts_dlp_*", "*_zones_web3_*"]
```

globのメタ文字（`*`、`?`、`[`）を含まないエントリは完全一致します — `docs`は
`docs`という名前のツールだけを除外し、`docs_search`を除外することはありません。

### 優先順位ルール

両方が存在する場合:

```yaml
tools:
  include: [create_issue]
  exclude: [create_issue, delete_issue]
```

`include`が優先されます。

### ユーティリティツールもフィルタリングする

Hermesが追加したユーティリティラッパーを個別に無効化することもできます。

```yaml
mcp_servers:
  docs:
    url: "https://mcp.docs.example.com"
    tools:
      prompts: false
      resources: false
```

これは次を意味します。
- `tools.resources: false`は`list_resources`と`read_resource`を無効化する
- `tools.prompts: false`は`list_prompts`と`get_prompt`を無効化する

### 完全な例

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [create_issue, list_issues, search_code]
      prompts: false

  stripe:
    url: "https://mcp.stripe.com"
    headers:
      Authorization: "Bearer ***"
    tools:
      exclude: [delete_customer]
      resources: false

  legacy:
    url: "https://mcp.legacy.internal"
    enabled: false
```

## すべてフィルタリングで除外されたらどうなる?

設定がすべての呼び出し可能なツールをフィルタリングで除外し、サポートされているすべてのユーティリティを無効化または省略している場合、Hermesはそのサーバーに対して空のランタイムMCPツールセットを作成しません。

これによりツールリストがクリーンに保たれます。

## ランタイムの動作

### 検出のタイミング

Hermesは起動時にMCPサーバーを検出し、それらのツールを通常のツールレジストリに登録します。

サーバーは、検出パス（起動時、`/reload mcp`、設定ウォッチャー）ごとに**同時に最大4つ**まで接続されます。
各stdioサーバーはそれぞれ独自の子プロセスツリーを生成するため、多数のサーバーを無制限に処理するパスでは、
以前はそれらすべてが同じ瞬間に起動していました — CPU/RAMの急増と、複数エージェントのフリートでは
プロバイダー呼び出しの同時集中が発生していました。`config.yaml`で調整できます。

```yaml
mcp:
  discovery_concurrency: 4   # max simultaneous server connects; 0 = unlimited
plugins:
  mcp_tools:                 # per-server include/exclude overrides for plugin MCP servers
    meshy:
      exclude: [delete_model]
```

`plugins.mcp_tools.<server>`は、`mcp_servers.<server>.tools`と同じ`include` / `exclude`のルールを、プラグインが提供するサーバーに、`mcp_servers`にコピーすることなく適用します（`include`が優先され、明示的な`include: []`はそのサーバーのすべてのツールを無効にし、両方のリストを消去すると上書きが削除され、プラグインをアンインストールするとそのエントリが消去されます）。

上限より多くのサーバーを持つパスはウェーブ単位で実行されます。各ウェーブには通常の120秒の予算があり
（パス全体の上限は300秒）、遅いフリートはタイムアウトするのではなく、遅れて完了します。

検出はバックグラウンドで実行され、Hermesがすでにツールを把握しているサーバーを待つことはありません。接続に
成功するたびに、Hermesはサーバーのツールリストを保存します。チャット、ワンショット実行、スケジュールされたジョブは、
サーバーが稼働中でも、遅くても、停止していても、保存済みのリストを使ってすぐに開始します。保存済みのリストは、
サーバーの設定が変わっていない間だけ使われます。

- まだ接続中のサーバーへのツール呼び出しは、チャットでは約1秒待ち、その後サーバーに到達できないことを
  伝えます。ワンショット実行（`hermes -q` / `hermes -z`）では最大
  `mcp_single_query_discovery_timeout`まで、スケジュールされたジョブではサーバーが接続または失敗するまで
  （`connect_timeout`）待ちます。これらには後続のターンがないためです。
- サーバーが実際には別のツールを提供していることがわかった場合、新しいチャットまたは`/reload mcp`で新しいリストが
  取得されます。開いているチャットは元のリストを保持するため、プロンプトキャッシュは有効なままです。
- 一度も接続したことのないサーバーには、保存済みのリストがありません。Hermesは最大5秒
  （`mcp_discovery_timeout`を5より大きく設定した場合はそれ以上）待ち、その後はそのサーバーなしで開始して、
  その旨を伝えます。新しいチャットまたは`/reload mcp`で追加されます。

```yaml
mcp_discovery_timeout: 1.5                # interactive sessions, in seconds
mcp_single_query_discovery_timeout: 15    # one-shot `hermes -q` / `hermes -z` runs: their tool calls
```

これらのキーが制限するのは起動時の待機だけです。サーバーごとの接続タイムアウト（`connect_timeout`）やツール呼び出しのタイムアウト（`timeout`）ではありません。

### 遅延起動

`lazy: true`のサーバーは、代わりにディスク上のスキーマキャッシュから登録されます。そのツールはすぐにレジストリに表示され、プロセスは最初のツール呼び出し時に生成されます（またはHTTPエンドポイントに接続されます）。キャッシュはライブ接続のたびに書き込まれるため、新規または変更されたサーバーの初回実行は常に即時起動になります。バナーとTUIのセッションパネルは、このようなサーバーをキャッシュされたツール数とともに**lazy**として表示し（`3 tool(s) (lazy, starts on first use)`）— これは失敗したサーバーではなく、正常に機能するサーバーです — 起動時の検出サマリーではこれを`N lazy, not spawned yet`として数えます。

### 動的ツール検出 [#dynamic-tool-discovery]

MCPサーバーは、`notifications/tools/list_changed`通知を送信することで、利用可能なツールが実行時に変化したことをHermesに通知できます。Hermesがこの通知を受け取ると、サーバーのツールリストを自動的に再取得してレジストリを更新します — 手動の`/reload mcp`は不要です。

これは、機能が動的に変化するMCPサーバー（例えば、新しいデータベーススキーマがロードされたときにツールを追加するサーバーや、サービスがオフラインになったときにツールを削除するサーバー）に便利です。

このリフレッシュはロックで保護されているため、同じサーバーからの連続した通知が重複するリフレッシュを引き起こすことはありません。プロンプトとリソースの変更通知（`prompts/list_changed`、`resources/list_changed`）は受信されますが、まだ対応されていません。

### ユニオン入力スキーマを持つツール [#tools-with-union-input-schemas]

ツールの入力スキーマをユニオン（例えばzodの`z.union`や`z.discriminatedUnion`）から生成するサーバーは、すべての引数をルートレベルの`anyOf`/`oneOf`/`allOf`のブランチ内に置き、多くの場合`"type": "object"`を付けません。Hermesはサーバーのツールがロードされるように欠けている型を補い、ブランチの引数をモデル向けの1つのフラットな引数リストに引き上げます。`action`のような判別子はenumになり、名前が必須になるのはすべての選択肢がそれを必要とする場合だけで、ツールの説明には`Argument sets (provide one): action="get", id | action="search", query`のような行が追加されます。サーバーは引き続き、各呼び出しを元のスキーマに照らして検証します。

### リロード

MCP設定を変更した場合は、次を使います。

```text
/reload mcp
```

これは設定からMCPサーバーをリロードし、利用可能なツールリストをリフレッシュします。これは、利用可能性によって制限されるツール（Docker、`HASS_TOKEN`のようなプラグインの認証情報、OAuthなど）を再プローブする明示的な方法でもあります。セッションのツールセットはそれ以外では固定されているため、セッションの途中で現れた認証情報やデーモンは、`/reload mcp`、`/new`、またはコンテキスト圧縮のときにのみ取り込まれます。サーバー自身がプッシュするランタイムのツール変更については、上記の[動的ツール検出](#dynamic-tool-discovery)を参照してください。

リロードすると、システムプロンプトに組み込まれたツールリストが再構築されるため、プロバイダーのプロンプトキャッシュが無効になります。そのため、先に確認が求められます（Approve Once / Always Approve / Cancel。`approvals.mcp_reload_confirm: false`でこの確認をオフにできます）。CLI、TUI、チャットプラットフォームでは、コマンドの後に単語を入力して回答できます。`/reload mcp now`は確認なしでリロードし、`/reload mcp always`はリロードしたうえで以後の確認をオフにし、`/reload mcp cancel`は何もリロードしません。表示言語の確認用の単語も同じように機能します。

実行中のメッセージングゲートウェイ（`hermes gateway run`）も、それ自体で`config.yaml`を監視しています。`mcp_servers`のエントリを削除するか`enabled: false`を設定すると、約1分以内にそのサーバーの接続が切断されます。新しく追加されたエントリは接続されます。最初の接続に失敗したサーバー（到達できないホストや、まだトークンを持っていないヘッドレスマシン上のOAuthサーバー）は、原因を修正すれば、接続クールダウンのスケジュール（30秒から始まり、最大10分まで倍増）に従って自動的に再試行されます。編集を反映させるのに再起動や`/reload mcp`は不要です。

**不正な形式のツール。** 定義がMCPスキーマに従っていないツール（`inputSchema`がない、`icons`がテキストで指定されているなど）はスキップされ、サーバーの他のツールは通常どおりロードされます。`hermes mcp test <server>`はスキップされた各ツールとその理由を示し、`agent.log`にも同じ警告が記録されます。

**指示のように読めるツールのテキスト。** Hermesは、各ツールの説明とパラメーターのテキストに、モデルを誘導するためによく使われる表現（「ignore previous instructions」、「do not tell the user」、`<system>`タグ）がないかを確認します。無害なツールも一致することがあるため、一致してもツールはブロックされません。`hermes mcp add`と`hermes mcp test <server>`は、一致した各ツールを理由とともに示すため、サーバーを信頼して使う前にそのテキストを読むことができ、`agent.log`にも同じ警告が記録されます。`hermes mcp test`は、`tools.include`/`tools.exclude`フィルターで除外されるツールについては警告しません。

**停止中のサーバー。** 失敗し続けるサーバー（初回の接続試行または再接続の予算を使い切ったもの）は停止状態になります。そのツールは削除され、Hermesは5分後に自動で1回再接続を試み、その後は失敗するたびに待ち時間を2倍にし、最大1時間まで延ばします。各試行でサーバーが起動されるのは1回だけなので、壊れた`npx`/`uvx`コマンドが短い間隔で繰り返し実行されることはありません。正常なセッションになると待ち時間は5分にリセットされ、`/reload mcp`を使うとすぐに再試行されます。

**レート制限されたサーバー。** HTTPサーバーが接続または再接続（ハンドシェイク、またはそれに続くツールの一覧取得）に`429 Too Many Requests`で応答した場合、Hermesは同じトランスポートとプロトコルを維持し（混雑しているサーバーであることは、SSEやハンドシェイクのサポートについて何も示しません）、サーバーの`Retry-After`ヘッダーが求める時間だけ、最大5分まで待ってから再試行します（それより長い`Retry-After`は5分として扱われます）。待ち時間がサーバーの接続タイムアウトより長い場合、最初の接続は「rate limited … retrying in Ns」エラーですぐに失敗します。待ち時間が終わるまで、新しいセッション、検出パス、初回使用時のツール呼び出しがそのサーバーに別の接続を送ることはありません。

**バックグラウンドでの期限切れOAuthトークン。** ゲートウェイ、`/reload mcp`、停止中のサーバーの定期的な自己プローブは、ブラウザを開くことはありません — フローを完了する人がそこにいないからです。リフレッシュトークンが無効になると、サーバーは`gateway.log`に警告を出して停止状態になります。`hermes mcp login <server>`（またはDesktop/ダッシュボードの*Authorize*ボタン）で一度再認可すると、停止中のサーバーは次のプローブで新しいトークンを取り込みます。トークンファイルが変更されるまで、新しいセッションを開始しても拒否されたトークンは再試行されません。再試行するのは時間指定の自己プローブだけなので、無効になった認可がプロバイダーのトークンエンドポイントに大量のリクエストを送ることはありません。

**拒否されたヘッダーの認証情報。** 設定されたヘッダー（`headers`内の静的な`Authorization: Bearer …`で、`auth: oauth`なし）で認証するリモートサーバーが、接続中に401または403で応答すると、ログに`credentials rejected (HTTP 401)`を残してすぐに停止状態になり、再試行をやめます。定期的な自己プローブも新しいセッションも、すでに拒否されたヘッダーを再送しません。新しいトークンを`config.yaml`（またはヘッダーが参照する`.env`の変数）に設定してください。停止中のサーバーは、変更後の次の自己プローブで、または`/reload mcp`を実行するとすぐに再接続します。

### ツールセット

設定された各MCPサーバーは、少なくとも1つの登録されたツールを提供する場合、ランタイムのツールセットも作成します。

```text
mcp-<server>
```

これにより、MCPサーバーをツールセットのレベルで扱いやすくなります。

## セキュリティモデル

### stdioのenvフィルタリング

stdioサーバーについて、Hermesはあなたの完全なシェル環境をそのまま渡すことはしません。

明示的に設定された`env`に加え、安全なベースラインのみが渡されます。これにより、偶発的なシークレットの漏洩が減ります。

### 設定レベルの公開制御

新しいフィルタリングサポートはセキュリティ制御でもあります。
- モデルに見せたくない危険なツールを無効化する
- 機微なサーバーには最小限のホワイトリストだけを公開する
- その面を公開したくない場合はリソース/プロンプトのラッパーを無効化する

## ユースケースの例

### 最小限のissue管理機能を持つGitHubサーバー

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [list_issues, create_issue, update_issue]
      prompts: false
      resources: false
```

次のように使います。

```text
Show me open issues labeled bug, then draft a new issue for the flaky MCP reconnection behavior.
```

### 危険なアクションを削除したStripeサーバー

```yaml
mcp_servers:
  stripe:
    url: "https://mcp.stripe.com"
    headers:
      Authorization: "Bearer ***"
    tools:
      exclude: [delete_customer, refund_payment]
```

次のように使います。

```text
Look up the last 10 failed payments and summarize common failure reasons.
```

### 単一のプロジェクトルート向けのファイルシステムサーバー

```yaml
mcp_servers:
  project_fs:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/my-project"]
```

次のように使います。

```text
Inspect the project root and explain the directory layout.
```

## トラブルシューティング

### MCPサーバーが接続しない

確認してください。

```bash
# Verify MCP deps are installed (already included in standard install)
cd ~/.hermes/hermes-agent && python -c "import pm; pm.sync_venv(['mcp'], explicit=True)"

node --version
npx --version
```

その後、設定を確認してHermesを再起動してください。

`agent.log`の起動時サマリーには、登録されなかったすべてのサーバーが、記録された接続エラーとともに
名前付きで表示されるため、消去法で失敗しているサーバーを突き止める必要はありません。

```
MCP: registered 116 tool(s) from 4 server(s) (2 failed: github (Connection closed); notion (HTTP 401 from POST https://mcp.notion.com/mcp))
```

以前の失敗によるリトライのクールダウン中であるためにこのパスでスキップされたサーバーは、
`not attempted (in retry cooldown)`として表示されます。

### リモート（HTTP）サーバーが接続を拒否する

`hermes mcp test <name>`は、サーバーが実際に何を返したかを報告します。MCP SDKが
`Server returned an error response`としか言えない場合（本文がJSON-RPCエラーではない4xx/5xx）、Hermesは
HTTPステータス、リクエストしたURL、レスポンス本文の先頭を付け加えます。

```
Streamable HTTP: Server returned an error response (HTTP 400 from POST http://host:27200/mcp:
{"jsonrpc":"2.0","error":{"code":-32020,"message":"Unsupported MCP-Protocol-Version"}})
```

まずステータスと本文を読んでください。`initialize`のPOSTに対する`400`/`405`は通常、そのエンドポイントが
SSEのみに対応している（`transport: sse`を設定する）か、前段のプロキシがリクエストを拒否していることを意味します。
`401`/`403`はトークンまたはOAuthの認可が誤っていることを意味します。HTML本文は、URLがMCPエンドポイントではなく
Webページを指していることを意味します。`hermes logs --level debug`では、さらに各接続試行で使われた正確なエンドポイントが表示されます。

### サーバーのレスポンスが大きすぎる

Hermesは、1つのHTTPレスポンス、またはストリーミングレスポンスの1つのSSEイベントにつき最大10 MiBまで受け付けるため、
大きな`tools/list`カタログやツール結果（例えばエディターのスクリーンショット）も収まります。レガシーのSSE
トランスポート（`transport: sse`）では、MCP SDKが各イベントを1 MiBに制限しており、それを引き上げる方法はありません。
サーバーがStreamable HTTPにも対応している場合は、そのエントリから`transport: sse`を削除してください。

### ツールが表示されない

考えられる原因:
- サーバーの接続に失敗した
- 検出に失敗した
- フィルタ設定がそのツールを除外した
- そのサーバーにユーティリティ機能が存在しない
- サーバーが`enabled: false`で無効化されている

意図的にフィルタリングしている場合は、これは想定どおりです。

### なぜリソースやプロンプトのユーティリティが表示されなかったのか?

Hermesは現在、次の両方が真の場合にのみそれらのラッパーを登録するためです。
1. あなたの設定がそれらを許可している
2. サーバーセッションが実際にその機能をサポートしている

これは意図的なもので、ツールリストを正直に保ちます。

## 並列ツール呼び出し

デフォルトでは、MCPツールは逐次的に — 1つずつ — 実行されます。MCPサーバーが、並行して実行しても安全なツール（例: 読み取り専用のクエリ、独立したAPI呼び出し）を公開している場合は、並列実行をオプトインできます。

```yaml
mcp_servers:
  docs:
    url: "https://mcp.example.com/mcp"
    supports_parallel_tool_calls: true
    sampling:
      enabled: false
    elicitation:
      enabled: false
```

`supports_parallel_tool_calls`が`true`の場合、Hermesはそのサーバーのツールを並列ツール呼び出しバッチに含めます。**同じサーバー**への呼び出しが重なって実行されるのは、Streamable HTTPで、サンプリングとエリシテーションの両方が無効な場合だけです。これらのコールバックはサーバー全体の状態を持つため、どちらか一方でも有効にするとRPCは直列化されたままになります。どちらもデフォルトで有効です。

stdio、明示的なレガシーSSE（`transport: sse`）、自動的なSSEフォールバックでは、オプトインしてもRPCは直列化されたままです。検出、リソース、プロンプトのユーティリティは既存のロックを維持します。オプトインは呼び出し元のエージェントに属し、エージェント同士が接続を共有する場合も同様です。この設定がない、または`false`の場合、呼び出しは逐次のままです。ツールの承認とリプレイの安全性に関するルールは変わりません。

:::caution
並列呼び出しは、ツールを同時に実行しても安全なMCPサーバーに対してのみ有効にしてください。ツールが共有状態、ファイル、データベース、外部リソースの読み書きを行う場合は、この設定を有効にする前に読み書きの競合状態を確認してください。
:::

## MCPサンプリングのサポート

MCPサーバーは、`sampling/createMessage`プロトコルを介してHermesにLLM推論をリクエストできます。これにより、MCPサーバーはHermesに代わってテキストを生成するよう依頼できます — LLMの機能を必要とするが独自のモデルアクセスを持たないサーバーに便利です。

サンプリングは、すべてのMCPサーバーに対して**デフォルトで有効**です（MCP SDKがサポートしている場合）。サーバーごとに`sampling`キーの下で設定します。

```yaml
mcp_servers:
  my_server:
    command: "my-mcp-server"
    sampling:
      enabled: true            # Enable sampling (default: true)
      model: "openai/gpt-4o"  # Override model for sampling requests (optional)
      max_tokens_cap: 4096     # Max tokens per sampling response (default: 4096)
      timeout: 30              # Timeout in seconds per request (default: 30)
      max_rpm: 10              # Rate limit: max requests per minute (default: 10)
      max_tool_rounds: 5       # Max tool-use rounds in sampling loops (default: 5)
      allowed_models: []       # Allowlist of model names the server may request (empty = any)
      log_level: "info"        # Audit log level: debug, info, or warning (default: info)
      expose_client_tools: false  # Advertise tool use in sampling requests (default: false)
```

サンプリングと、サンプリングでのツール使用は別々のスイッチです。`enabled: true`の場合、Hermesはプレーンテキストのサンプリングリクエストに応答します。サンプリングリクエストにツール定義を添付できること（MCPの`sampling.tools`機能）をサーバーに伝えるのは、`expose_client_tools: true`を設定した場合だけです。これをオンにすると、モデルは、サーバーが提供したツールのツール呼び出しでサンプリングリクエストに応答できます。それらのツールを実行するのはHermesではなくサーバーであり、`max_tool_rounds`がループの最大ラウンド数を制限します。

サンプリングハンドラには、暴走する使用を防ぐためのスライディングウィンドウ式レートリミッター、リクエストごとのタイムアウト、ツールループの深さ制限が含まれます。メトリクス（リクエスト数、エラー、使用トークン数）はサーバーインスタンスごとに追跡されます。

特定のサーバーでサンプリングを無効化するには:

```yaml
mcp_servers:
  untrusted_server:
    url: "https://mcp.example.com"
    sampling:
      enabled: false
```

## ツールのコストと支出上限 [#tool-costs-and-spend-limits]

一部のMCPサーバーは、呼び出しのたびに実際のお金やクレジットを消費します（画像、動画、3Dの生成、有料API）。サーバーエントリでは、各ツールのコストとチャットごとの予算を宣言できます。

```yaml
mcp_servers:
  renders:
    command: "render-mcp"
    trust: untrusted
    tool_costs:
      create_image: 20                                   # about 20 credits per call
      animate: {credits: [5, 20], note: "per animation"}  # a range, with a short note
      get_status: 0                                       # free; same as leaving it out
    spend_limit: 100     # per chat; 0 or absent = no limit
    cost_unit: credits   # label in prompts (default: credits)
```

- 承認プロンプトにはコストが表示されます: `Costs about 20 credits.`または`Costs 5-20 credits (per animation).`。さらに、チャットで何らかの支出があった時点で`This chat has used about 40 credits on 'renders' (limit 100).`が表示されます。
- Hermesはチャットごと・サーバーごとに累計を保持し、承認して開始したコスト付きの呼び出しごとに宣言された値（範囲の場合は上限値）を加算します。拒否またはブロックされた呼び出しは何も加算しません。サーバーが呼び出しを受け取る前に停止した場合でも加算され、これはより早く確認を求める方向に倒すためです。累計はメモリ上に保持されます。これは1つの会話の予算であり、ベンダーの請求額ではありません。
- コンテキスト圧縮や`/branch`によって会話が新しいセッションIDで継続される場合、累計は会話に引き継がれます。新しいチャットを開始すると（CLIでの`/new`、Desktopでの新しいチャット）新しい累計が始まります。メッセージングプラットフォームでは累計はチャットに属するため、そこでは`/new`の後も維持されます。各cron実行はそれぞれ独自の累計を持ちます。Hermesを再起動するとすべての累計がリセットされます。
- `spend_limit`がある場合、チャットの上限を超えることになるコスト付きの呼び出しは、それ以外では決して確認を求めない`trust: full`サーバーであっても事前に確認を求め、そのチャットでのそれ以降のコスト付きの呼び出しもすべて再度確認を求めます。このプロンプトはAllow OnceとDenyのみを提示し、そのツールに対する以前のSessionまたはAlwaysの回答によって抑制されることはありません。誰も回答できない場所（cronジョブ、`hermes chat -q`、承認者のいないゲートウェイ）では、呼び出しは実行されずに拒否され、モデルには再試行しないよう伝えられます。
- 上限未満では、`trust: full`サーバーは引き続き確認なしでコスト付きのツールを実行します。`trust: untrusted`サーバーでは、すべてのツール呼び出しが確認を求め（信頼されていないサーバーのアノテーションは信頼されないため、`readOnlyHint: true`のアノテーションが付いたツールも含みます）、そのプロンプトにコストが表示されるようになります。
- [YOLO](../security.md#yolo-mode)（`/yolo`、`--yolo`）と`approvals.mode: off`は`trust: untrusted`のプロンプトをスキップしますが（`/yolo`はそのチャット、`--yolo`はそのプロセス、`approvals.mode: off`はそのエージェントに対して）、支出上限はスキップしません。上限未満ではコスト付きの呼び出しは確認なしで実行され、上限を超えることになる呼び出しは引き続き確認を求めます（または、`approvals.mode: off`のcronジョブのように誰も回答できない場所では拒否されます）。
- 不正な形式の`tool_costs`、`spend_limit`、`cost_unit`があると、そのキーを挙げたエラーとともにサーバーがスキップされるため、宣言した予算が黙って破棄されることはありません。サーバーが提供していない`tool_costs`のキー（タイプミスや、Hermesの`mcp_<server>_`という表示用プレフィックスをコピーしてしまった場合）は、接続時に警告で名前が挙げられます。サーバー自身のツール名を使ってください。

[ポータブルプラグインパッケージ](../../developer-guide/plugins/index.md#portable-agent-plugins-v1-packages)は、そのサーバーについて同じテーブルを宣言できます。同じ名前の`mcp_servers`エントリを追加した場合（例えば`trust: full`を設定するため）でも、あなたのエントリがそれらのキー自体を設定しない限り、パッケージの`tool_costs`、`spend_limit`、`cost_unit`は引き続き適用されます。`spend_limit: 0`でパッケージの上限を無効にでき、`tool_costs: {}`でそのコストを破棄できます。

## MCPエリシテーションのサポート [#mcp-elicitation-support]

MCPサーバーは、`elicitation/create`プロトコル（mcp Python SDK ≥ 1.11.0）を介して、ツール呼び出しの途中でユーザーに構造化された入力を求めることができます。Hermesは**フォームモード**のエリシテーションを、セッション自身のclarifyの面 — CLI/TUIの質問パネル、Desktopのカード、メッセージングプラットフォームのclarifyプロンプト — で尋ねるため、セッションがどこにあってもリクエストがあなたに届きます。サーバーが求める各フィールドは1つの質問になります（enumとはい/いいえのフィールドは選択肢、それ以外は自由入力）。回答はサーバーのスキーマ（整数、範囲、長さ、`email`/`uri`/`date`/`date-time`の形式）に照らして検査され、誤った回答は最大2回まで再度尋ねられ、その後フォームは拒否されます。すべてのフィールドをスキップすると（フォールバックするデフォルトがない場合）拒否になり、プロンプトを閉じるとキャンセルになります。回答はそのMCPサーバーにのみ送られ、会話には入りません。フィールドのないフォームは、はい/いいえの質問になります。メッセージングプラットフォームでは、許可を求めるフォーム（フィールドがないもの、または`allow_once`を提示する単一選択のもの）は、代わりにAllow OnceとDenyを備えた承認プロンプトに送られ、[承認に回答できる](../security.md#who-can-answer-an-approval-in-a-shared-chat-approvalsapprovers)人だけが許可できます。はい/いいえのフィールドなど、別の形で書かれた許可の質問は、引き続きclarifyの質問として尋ねられます。clarifyの面が紐付けられていない場合、リクエストは承認プロンプトにフォールバックしますが、そこで回答できるのは1回のAllow Onceで埋められるフォームだけです。YOLOと`approvals.mode: off`は、許可のフォームを含め、これらに代わりに回答しません。尋ねているのはHermesではなくサーバーだからです。cronなどの無人のセッションでは拒否されます。**URLモード**のエリシテーション（サーバーが外部URLを案内するもの）は、未サポートとして拒否されます。

エリシテーションは、サーバーごとに**デフォルトで有効**です。`elicitation`キーの下で設定します。

```yaml
mcp_servers:
  my_server:
    command: "my-mcp-server"
    elicitation:
      enabled: true    # default: true
      timeout: 300     # seconds to wait for your answer, for the whole form (default: 300)
```

5分のデフォルトタイムアウトはゲートウェイの承認のデフォルトに合わせたもので、非同期の面にいるユーザーが、サーバーが諦める前に応答する時間を確保できます。タイムアウトが過ぎると、サーバーにはリクエストがキャンセルされたと伝えられ、そのフォームの質問はそれ以上行われません。すでに画面に表示されている質問は、回答するか閉じるまで（またはclarifyのタイムアウトで終了するまで）残り、その遅れた回答は破棄されます。サーバーごとのメトリクス（リクエスト、承諾、拒否、エラー）はハンドラ上で追跡されます。

## MCPイベント（実験的） [#mcp-events-experimental]

一部のMCPサーバーは、上流で何かが起きたとき（新しいメール、インシデント、フィードの新しい項目）に、
[MCPイベントの設計スケッチ](https://github.com/modelcontextprotocol/experimental-ext-triggers-events/blob/main/docs/design-sketch-proposal.md)の
`events/*`メソッドを通じてエージェントに通知できます。
この提案はまだワーキンググループのドラフトです。Hermesはその**webhook**配信モードを実装しています。
サーバーは各イベントをゲートウェイの[webhookリスナー](../messaging/webhooks.mdx)にPOSTし、各イベントは
他のwebhookルートと同じようにエージェントの実行を開始します。

サーバーごとにこれを有効にし、webhookリスナーの公開HTTPSアドレスをHermesに伝えてください（サーバーは
プレーンHTTPのコールバックを拒否するため、ポート8644の前段にTLS終端のリバースプロキシまたはトンネルを置いてください）。

```yaml
mcp_servers:
  ambush:
    url: "https://example.com/mcp"
    events: true          # registers the event utility tools for this server

platforms:
  webhook:
    enabled: true
    extra:
      public_url: "https://hermes.example.com"
```

その後、サーバーにはさらに3つのユーティリティツールが追加されます。

- `list_event_types`: サーバーが提供するイベントタイプと、それらに対する現在のサブスクリプション
- `subscribe_event`: イベントの引数、イベント到着時に行うこと
  （`instructions`、最大2000文字）、各実行の結果の送り先（`deliver`、
  `deliver_chat_id`）を指定してサブスクライブします。サブスクリプションは無人のエージェント実行を開始するため、
  すべてのサブスクリプションについて承認を求められます。承認には指示と送り先が完全な形で表示されます。
- `unsubscribe_event`: サブスクリプションをキャンセルします

各サブスクリプションは、独自の`whsec_`署名シークレットを持つ動的なwebhookルートとして保存されます（`hermes webhook list`で表示されます）。
認可とリプレイカーソルはその横の`mcp_event_subscriptions.json`に保持されるため、ルート自体が変わるのは、
異なる指示や異なる送り先で再サブスクライブしたときだけです。Hermesはサーバーの署名付き検証チャレンジに応答し、
`eventId`でイベントの重複を排除し、MCP接続が維持されている間は、サーバーが付与した有効期間が切れる前に
サブスクリプションを更新します（再接続のたびにも更新します）。`lazy: true`や
`idle_timeout_seconds`を使うと接続が常に維持されるとは限らないため、次の接続で再サブスクライブされるまで
サブスクリプションが失効することがあります。サーバーが恒久的に拒否した更新
（アクセスの取り消し、イベントタイプの削除、引数が無効になった）はルートを削除します。その他の
失敗はバックオフ付きで再試行されます。webhookダッシュボードでルートをオフにするとサブスクリプションは
失効し、再びオンにすると再サブスクライブされます。サーバーがサブスクリプションを終了した場合、
Hermesはルートを削除して`deliver`ターゲットに通知します。イベントは
`hermes gateway run`が実行されている間にのみ届きます。イベントのペイロードは全体がそのまま実行に渡され、
1つのツール結果に収まらないほど大きいもの（100,000文字）は、プレビューと、全体を含むファイルのパスになります。イベントのペイロードは外部データです。イベントの実行では、他のwebhookルートと同じ制限付きの組み込みツールに加えて、有効なMCPサーバーが使われます（それらを制限するには[ルートごとのツールセット](../messaging/webhooks.mdx#per-route-toolsets)を参照）。制限は`platform_toolsets.webhook`で設定してください。同じイベントを再度サブスクライブするとルートが書き直され、そこに手動で追加した`toolsets`キーは削除されます。そこで`no_mcp`を使っている場合は、`hermes tools`でwebhookのツールを変更すると`no_mcp`が削除されるため、その後で追加し直してください。
リスナーのルートごとのレート制限（`platforms.webhook.extra.rate_limit`、デフォルトは1分あたり30回）は
イベントの配信にも適用されます。サーバーは拒否された配信を再試行しない場合があるため、頻繁に発生するイベントタイプでは
上限を引き上げてください。

まだサポートされていないもの: `poll`および`push`配信モード、そして
`gateway.multiplex_profiles`の下のセカンダリエージェントから行うサブスクリプション。

## HermesをMCPサーバーとして実行する [#running-hermes-as-an-mcp-server]

Hermesは自身がMCPサーバー**になる**こともできます。これにより、Claude Code、Claude Desktop、Cursor、Codex、または任意のMCPクライアントが、メッセージングの会話を一覧表示して読み取り、新しいメッセージを待ち、Hermesが接続しているすべてのプラットフォームをまたいでメッセージを送信でき、さらに任意でHermes自身のWeb、ブラウザ、ビジョン、画像生成、スキル、TTSのツールを呼び出すこともできます。これは公式の**mcp-serve**プラグインとして提供されています。

```bash
hermes plugins install mcp-serve
```

```json
{
  "mcpServers": {
    "hermes": {
      "command": "hermes",
      "args": ["mcp-serve"]
    }
  }
}
```

以前は`hermes mcp serve`として組み込まれていました。`"args": ["mcp", "serve"]`で設定されたMCPクライアントは、それを`["mcp-serve"]`に変更します。ツール名とパラメータは変わっておらず、`hermes mcp serve`は現在、新しい表記とインストール行を表示します。ツール、`--tools`モードとその安全上の制限については、[プラグインのREADME](https://github.com/NousResearch/hermes-official-plugins/tree/main/mcp-serve)に記載されています。

## 関連ドキュメント

- [HermesでMCPを使う](../../guides/use-mcp-with-hermes.md)
- [CLIコマンド](../../reference/cli-commands.md)
- [スラッシュコマンド](../../reference/slash-commands.md)
- [FAQ](../../reference/faq.md)

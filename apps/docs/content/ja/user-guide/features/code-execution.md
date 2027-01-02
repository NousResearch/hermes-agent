---
sidebar_position: 8
title: "コード実行"
description: "RPCツールアクセスを備えたプログラム的なPython実行 — 複数ステップのワークフローを1ターンに集約する"
---

# コード実行（プログラム的なツール呼び出し）

`execute_code` ツールは、エージェントがHermesのツールをプログラム的に呼び出すPythonスクリプトを書けるようにし、複数ステップのワークフローを1回のLLMターンに集約します。スクリプトはエージェントホスト上の子プロセスで実行され、UnixドメインソケットのRPCを通じてHermesと通信します。

## 仕組み

1. エージェントは `from hermes_tools import ...` を使ったPythonスクリプトを書きます
2. Hermesは、RPC関数を備えた `hermes_tools.py` スタブモジュールを生成します
3. HermesはUnixドメインソケットを開き、RPCリスナースレッドを開始します
4. スクリプトは子プロセスで実行されます — ツール呼び出しはソケットを通じてHermesに戻ります
5. LLMに返されるのはスクリプトの `print()` 出力のみで、中間的なツール結果はコンテキストウィンドウに入りません

```python
# The agent can write scripts like:
from hermes_tools import web_search, web_extract

results = web_search("Python 3.13 features", limit=5)
for r in results["data"]["web"]:
    content = web_extract([r["url"]])
    # ... filter and process ...
print(summary)
```

**スクリプト内で利用可能なツール:** `web_search`、`web_extract`、`read_file`、`write_file`、`search_files`、`patch`、`terminal`（フォアグラウンドのみ）。

## エージェントがこれを使うとき

エージェントは、次のような場合に `execute_code` を使用します。

- 間に処理ロジックを挟む**3回以上のツール呼び出し**
- 大量データのフィルタリングまたは条件分岐
- 結果に対するループ

主な利点: 中間的なツール結果はコンテキストウィンドウに入らず — 最終的な `print()` 出力のみが返ってくるため、トークン使用量を劇的に削減します。

## 実践的な例

### データ処理パイプライン

```python
from hermes_tools import search_files, read_file
import json

# Find all config files and extract database settings
matches = search_files("database", path=".", file_glob="*.yaml", limit=20)
configs = []
for match in matches.get("matches", []):
    content = read_file(match["path"])
    configs.append({"file": match["path"], "preview": content["content"][:200]})

print(json.dumps(configs, indent=2))
```

### 複数ステップのWebリサーチ

```python
from hermes_tools import web_search, web_extract
import json

# Search, extract, and summarize in one turn
results = web_search("Rust async runtime comparison 2025", limit=5)
summaries = []
for r in results["data"]["web"]:
    page = web_extract([r["url"]])
    for p in page.get("results", []):
        if p.get("content"):
            summaries.append({
                "title": r["title"],
                "url": r["url"],
                "excerpt": p["content"][:500]
            })

print(json.dumps(summaries, indent=2))
```

### 一括ファイルリファクタリング

```python
from hermes_tools import search_files, read_file, patch

# Find all Python files using deprecated API and fix them
matches = search_files("old_api_call", path="src/", file_glob="*.py")
fixed = 0
for match in matches.get("matches", []):
    result = patch(
        path=match["path"],
        old_string="old_api_call(",
        new_string="new_api_call(",
        replace_all=True
    )
    if "error" not in str(result):
        fixed += 1

print(f"Fixed {fixed} files out of {len(matches.get('matches', []))} matches")
```

### ビルドとテストのパイプライン

```python
from hermes_tools import terminal, read_file
import json

# Run tests, parse results, and report
result = terminal("cd /project && python -m pytest --tb=short -q 2>&1", timeout=120)
output = result.get("output", "")

# Parse test output
passed = output.count(" passed")
failed = output.count(" failed")
errors = output.count(" error")

report = {
    "passed": passed,
    "failed": failed,
    "errors": errors,
    "exit_code": result.get("exit_code", -1),
    "summary": output[-500:] if len(output) > 500 else output
}

print(json.dumps(report, indent=2))
```

## 実行モード

`execute_code` には、`~/.hermes/config.yaml` の `code_execution.mode` で制御される2つの実行モードがあります。

| モード | 作業ディレクトリ | Pythonインタープリター |
|------|-------------------|--------------------|
| **`project`**（デフォルト） | セッションの作業ディレクトリ（`terminal()` と同じ） | アクティブな `VIRTUAL_ENV` / `CONDA_PREFIX` のpython、なければHermes自身のpythonにフォールバック |
| `strict` | ユーザーのプロジェクトから隔離された一時ステージングディレクトリ | `sys.executable`（Hermes自身のpython） |

**`project` のままにすべきとき:** `import pandas`、`from my_project import foo`、または `open(".env")` のような相対パスを、`terminal()` の中と同じように動作させたい場合。これはほとんどの場合に望ましい挙動です。

**`strict` に切り替えるべきとき:** 最大限の再現性が必要な場合 — ユーザーがどのvenvをアクティブにしたかに関係なく、毎セッション同じインタープリターを使いたい、かつスクリプトをプロジェクトツリーから隔離したい（相対パス経由でプロジェクトファイルを誤って読み込むリスクがない）場合。

```yaml
# ~/.hermes/config.yaml
code_execution:
  mode: project   # or "strict"
```

`project` モードでのフォールバックの挙動: `VIRTUAL_ENV` / `CONDA_PREFIX` が未設定、壊れている、または3.8より古いPythonを指している場合、リゾルバーはクリーンに `sys.executable` にフォールバックします — エージェントが動作するインタープリターを持たない状態になることは決してありません。

セキュリティ上重要な不変条件は、両モードで同一です。

- 環境のスクラブ（APIキー、トークン、認証情報の除去）
- ツールのホワイトリスト（スクリプトは `execute_code` を再帰的に呼び出したり、`delegate_task` やMCPツールを呼び出したりできません）
- リソース制限（タイムアウト、stdout上限、ツール呼び出し上限）

モードを切り替えると、スクリプトがどこで実行され、どのインタープリターが実行するかが変わりますが、どの認証情報が見えるか、どのツールを呼び出せるかは変わりません。

## 永続セッションカーネル

同じセッション、実行モード、インタープリター、ツールセットに対する呼び出しでは、
Python の子プロセスが再利用されます。import、変数、読み込んだデータはセル間で
保持され得ます。子プロセスの環境はカーネルの起動時に固定されます。

`terminal` でディレクトリを変更しても（`cd some/dir`）、同じカーネルが維持されます: 次のセルは、
変数をそのまま保持して新しいディレクトリで実行されます。セル自身の `os.chdir()` も、
ターミナルのディレクトリが再び変わるまで、以降のセルに引き継がれます。

そのカーネルの状態を破棄するには `reset: true` を渡します。タイムアウトや中断されたカーネルでも
状態が失われることがあります。後からターミナルの環境を変更しても、既存のカーネル内で
すでに見えているとは考えないでください。旧来の `code_execution.kernel_mode`
設定は、もはや独立したスイッチではありません。

## リソース制限

| リソース | 制限 | 備考 |
|----------|-------|-------|
| **タイムアウト** | 5分（300秒） | スクリプトはSIGTERMで終了され、5秒の猶予後にSIGKILLされます |
| **Stdout** | 50 KB | 先頭と末尾がインラインで表示されます。完全な出力は `~/.hermes/cache/exec/` に保存され、そのパスが結果に含まれます |
| **Stderr** | サブプロセスからの10 KB | 出力に含まれます。制限を超えると、先頭部分が保持され、欠けている量が通知されます |
| **ツール呼び出し** | 実行あたり50回 | 制限に達するとエラーが返されます |
| **ツール呼び出しのサイズ** | 呼び出しあたり約64 MiB | 固定で、設定できません。ローカルカーネルでは、1回の `hermes_tools` 呼び出しのJSONエンコードされたリクエスト（ツール名と引数）が、終わる前にこのサイズを超えると、それ以上読み取られません: その呼び出しは失敗し（通常は接続エラー）、以降の呼び出しは機能します。サイズはソケットの読み取りの合間に確認されるため、最大で読み取り1回分（64 KiB）大きいリクエストは処理されることがあります |

この表はデフォルト値を示しています。ツールの説明には、Hermes がそれを構築した時点で有効な制限が表示されます。制限を編集した後は、新しいセッションを開始してその説明を更新してください。実行には現在の設定が使われます。ローカルとリモートのカーネルではゼロの扱いが異なるため、タイムアウトには正の整数を使ってください。両方の制限は `config.yaml` で設定します。

```yaml
# In ~/.hermes/config.yaml
code_execution:
  mode: project      # project (default) | strict
  timeout: 300       # Max seconds per script (default: 300)
  max_tool_calls: 50 # Max tool calls per execution (default: 50)
```

## 呼び出し間の状態（セッションカーネル）

ローカルのターミナルバックエンドでは、`execute_code` は呼び出しのたびに新しいインタープリターを起動するわけではありません。各セッションは永続的な Python カーネルを持つため、ある呼び出しでの変数、import、読み込んだデータを次の呼び出しで利用できます。エージェントはデータセットを毎回読み直す代わりに、1回読み込んで複数のターンにわたって照会できます。サブエージェントは独自のカーネルを持ち、カーネルがセッション間で共有されることはありません。サブエージェントのカーネルはちょうどそのサブエージェントが存在する間だけ生存します: サブエージェントの実行中はライブカーネルの上限から除外され（広いファンアウトでも、兄弟のカーネルがタスク途中で追い出されることはなくなりました）、サブエージェントが終了すると破棄されます。

カーネルが終了する条件:

- **タイムアウトまたは中断。** タイムアウトに達した（または中断された）セルはカーネルプロセスを終了させ、その状態は意図的に失われます。結果にはその旨と、その時点までにセルが出力した内容（最初の100万文字）が含まれ、次の呼び出しでは新しいカーネルが起動します。
- **`reset=true`。** エージェントは `reset: true` を渡してカーネルの状態を破棄し、クリーンな状態から始められます。これは環境の変更を反映させる方法でもあります: カーネルの環境は起動時に固定されるため、新たに許可リストに追加されたパススルー変数は、カーネルがリセットされるまで見えません。
- **アイドルタイムアウトと追い出し。** カーネルは、セッションの終了時、`code_execution.kernel_idle_timeout` 秒（デフォルト 1800）アイドル状態が続いた後、または `code_execution.max_session_kernels`（デフォルト 4）を超えるトップレベルセッションのカーネルが生存していて最も古いものが追い出されたときに終了します（実行中のサブエージェントのカーネルは上限に数えられません）。カーネルが自ら終了することもあります。これらのいずれの場合も、そのセッションで代わりのカーネルを起動する次の呼び出しが、`state_lost: true` と原因を示す `note` を報告するため、エージェントは `NameError` から推測することなく、以前の変数が失われた理由を把握できます。届けられなかった報告（代わりのカーネルの起動に失敗し、呼び出しがワンショット実行にフォールバックした場合）は、その次の呼び出しまで持ち越されます。`reset=true`、`/new`、セッションのクローズは意図的なものであるため、何も報告しません。

すべてのデスクトップチャットと、ゲートウェイが提供するすべてのチャットは、1つのバックエンドプロセスを共有し、したがって1つの上限を共有します（ローカルとリモートバックエンドのカーネルは別々に数えられます）。上限を超える数のチャットが同時に `execute_code` を使う場合は、`max_session_kernels` を引き上げてください: アイドル状態のカーネルのコストは数十MBです。

**編集されたモジュール。** カーネルはインポートしたすべてのモジュールを保持するため、プロジェクトのファイルが編集された後も、次のセルは以前に読み込まれたコードを実行し続けます。その場合、結果には編集されたモジュール名を示す警告が付き（ローカルカーネルでは `warning`、リモートバックエンドでは `kernel.warning`）、エージェントは `importlib.reload()` でそれらを再読み込みするか、`reset: true` を渡すことができます。このためにカーネルの状態が破棄されることはありません。標準ライブラリとインストール済みパッケージは監視されません。

セキュリティの枠組みはワンショットのスクリプトと同じです: 環境のスクラブ、ツールのホワイトリスト、呼び出しごとのツール予算はすべてのセルに適用され、ツール呼び出しの権限（承認、セッション、許可リスト）はセルごとに再バインドされます。

```yaml
# ~/.hermes/config.yaml
code_execution:
  kernel_idle_timeout: 1800   # seconds a kernel may sit idle before it is reaped
  max_session_kernels: 4      # kernels kept alive at once; oldest is evicted past this
```

**リモートバックエンド**（Docker、SSH、Modal）は、同じ契約でリモートのセッションカーネルを実行します。バックエンド上でカーネルを起動できない場合、Hermes は各呼び出しを単独のスクリプトとして実行する方式にフォールバックし、その旨を結果に示します。

**大きなコマンド出力。** スクリプト内では、`terminal()` は最大5,000,000文字までコマンドの出力をそのまま返すため、`json.loads(terminal("gh api ...")["output"])` を解析できます。[`tool_output.max_bytes`](../configuration.mdx) をデフォルトの50,000から変更している場合は、その制限がスクリプト内でも適用されます。スクリプトが出力する内容は、引き続き以下のとおり制限されます。

**大きな出力。** サブプロセスの出力も含め、50 KB を超える stdout は先頭と末尾がインラインで表示され、完全なテキストは `~/.hermes/cache/exec/` 配下に保存されてそのパスが結果に含まれるため、エージェントはスクリプトを再実行する代わりに `read_file` でページ送りしながら読めます。

## スクリプト内でのツール呼び出しの仕組み

スクリプトが `web_search("query")` のような関数を呼び出すと、次のようになります。

1. 呼び出しはJSONにシリアライズされ、Unixドメインソケットを通じて親プロセスに送られます
2. 親は標準の `handle_function_call` ハンドラを通じてディスパッチします
3. 結果はソケットを通じて返されます
4. 関数は解析された結果を返します

これは、スクリプト内のツール呼び出しが通常のツール呼び出しと同一に振る舞うことを意味します — 同じレート制限、同じエラー処理、同じ機能です。異なる点は2つあります: `terminal()` はフォアグラウンド専用で（`background` や `pty` パラメータは使えません）、`device` パラメータは拒否されます。スクリプトから呼び出された `terminal` とファイルツールは、常にエージェント自身のターミナルバックエンドを使います。[あなたのコンピューター](execution-on-this-computer.md)や保存済みのマシンに送ることはできません。エージェントは、自身のツール呼び出しで `device` を使います。

## エラー処理

スクリプトが失敗すると、エージェントは構造化されたエラー情報を受け取ります。

- **非ゼロ終了コード**: stderrが出力に含まれるため、エージェントは完全なトレースバックを見られます
- **タイムアウト**: スクリプトは終了され、エージェントは `"Script timed out after 300s and was killed."` を見ます
- **中断**: 実行中にユーザーが新しいメッセージを送信した場合、スクリプトは終了され、エージェントは `[execution interrupted — user sent a new message]` を見ます
- **ツール呼び出し制限**: 制限（デフォルト50）を超えた呼び出しは、実行されずにエラーを返します。最初の拒否は、スクリプトが正常に終了した場合でも `tool_errors` に表示されます。`tool_calls_made` は、ディスパッチされた呼び出しだけを数えます。不完全な結果がないか確認し、残りの作業は新しいセルで続けてください。

レスポンスには常に `status`（success/error/timeout/interrupted）、`output`、`tool_calls_made`、`duration_seconds` が含まれます。

## セキュリティ

:::danger[セキュリティモデル]
子プロセスは**最小限の環境**で実行されます。APIキー、トークン、認証情報はデフォルトで除去されます。スクリプトはRPCチャネルを通じてのみツールにアクセスします — 明示的に許可されない限り、環境変数からシークレットを読み取ることはできません。
:::

名前に `KEY`、`TOKEN`、`SECRET`、`PASSWORD`、`CREDENTIAL`、`PASSWD`、`AUTH` を含む環境変数は除外されます。名前が `_PASS` で終わるもの、パスワードを含むデータベースURL（`postgres://user:password@host` など。PostgreSQL、CockroachDB、MySQL、MariaDB、SQL Server、Oracle、ClickHouse、MongoDB、Redis、AMQPのURLが確認されます）、インストール済みのプラグインがシークレットと宣言した名前（`type: secret` の設定。プラットフォームプラグイン以外のプラグインでは、`secret` または `password` と指定された `requires_env` エントリも含む）も同様に除外されます。安全なシステム変数（`PATH`、`HOME`、`LANG`、`SHELL`、`PYTHONPATH`、`VIRTUAL_ENV` など）のみが渡されます。1つの Hermes プロセスが複数のプロファイルを扱う場合、別のプロファイルのために実行されるスクリプトは、ターミナルコマンドと同様に、Hermes の起動に使われたプロファイルの値（その `.env`）なしで開始します。`PATH`、`LANG`、`PYTHONPATH`、`VIRTUAL_ENV` などのプロセス全体の名前は、そのプロファイルの `.env` が独自の値を設定している場合でも、Hermes の起動時の値を維持します。

承認: ゲートウェイのセッションでは、スクリプトは実行前に全体として承認されます。ローカルの CLI、TUI、Desktop、ACP のセッションでは、あなたが入力したターンにはスクリプト全体に対するプロンプトは表示されません: スクリプト内の Python レベルのファイル操作やプロセス操作はプロンプトなしで実行され、`terminal()` の呼び出しだけが確認を求めます。注入されたターンや自動化のターンでは、スクリプト全体に対するプロンプトが維持されます。あなたが入力したターンでもスクリプト全体に対するプロンプトを表示するには、`approvals.ask_in_local_turns.execute_code: true` を設定します。[`execute_code` スクリプト](../security.md#execute-code-scripts)を参照してください。

### スキルの環境変数パススルー

スキルがそのfrontmatterで `required_environment_variables` を宣言している場合、それらの変数はスキルが読み込まれた後に `execute_code` と `terminal` の両方の子プロセスへ**自動的に渡されます**。これにより、任意のコードに対するセキュリティ姿勢を弱めることなく、スキルが宣言したAPIキーを使えるようになります。

スキル以外のユースケースでは、`config.yaml` で変数を明示的に許可リストに登録できます。

```yaml
terminal:
  env_passthrough:
    - MY_CUSTOM_KEY
    - ANOTHER_TOKEN
```

詳細は[セキュリティガイド](../security.md#environment-variable-passthrough)を参照してください。

### 子プロセス内の `HERMES_*` 変数

子プロセスが受け取る運用上の `HERMES_*` 変数は、完全一致の名前による小さな固定セットだけです。

- `HERMES_HOME`
- `HERMES_PROFILE`
- `HERMES_CONFIG`
- `HERMES_ENV`

（加えて、RPC チャネルが機能するように Hermes が明示的に注入する `HERMES_RPC_DIR` / `HERMES_RPC_SOCKET` / `TZ` / `HOME`）。

:::note[挙動の変更]
以前のバージョンでは、名前が `HERMES_` で始まる**あらゆる**変数が子プロセスに
渡されていました。この広いプレフィックスは、セキュリティ強化のために削除されました: シークレットの部分文字列に一致しない
`HERMES_*` という名前の設定（たとえば `HERMES_BASE_URL`、`HERMES_KANBAN_DB`、`HERMES_*_WEBHOOK`
エンドポイントなど）が、任意のサンドボックス化されたコードに漏れる可能性があったためです。

`execute_code` スクリプト — またはそれが import 時に読み込むリポジトリ/プラグインのモジュール —
が上記4つの運用上の名前以外の `HERMES_*` 変数に依存していた場合、子プロセス内ではその変数が
**未設定**になります。この削除は意図的なものであり、
バグではありません。
:::

**回避策 — 変数を明示的に許可する。** どちらの方法も、変数を
`execute_code` *と* `terminal` の両方の子プロセスに渡し、どちらもシークレット除去の保証を
弱めません（Hermes が管理するプロバイダーの認証情報が、この方法で再許可されることは
決してありません）。

1. **マシンごと、`config.yaml` で** — 正確な変数名を
   パススルーの許可リストに追加します。

   ```yaml
   terminal:
     env_passthrough:
       - HERMES_KANBAN_DB
       - HERMES_BASE_URL
   ```

2. **スキルごと、スキルの frontmatter で** — 宣言しておくと、そのスキルが
   読み込まれるたびに自動的に登録されます。

   ```yaml
   required_environment_variables:
     - HERMES_KANBAN_DB
   ```

**診断方法。** 子プロセスが許可リストにない `HERMES_*` 変数を1つ以上削除すると、
Hermes はそれらの名前を示し、`env_passthrough` という逃げ道を案内する1行の `debug` ログを出力します。
スクリプトが `HERMES_*` 変数が欠けているかのように振る舞う場合は、デバッグログを有効にして実行し（`hermes logs --level
DEBUG`、または `~/.hermes/logs/agent.log` を確認）、
`execute_code: dropped N non-allowlisted HERMES_* var(s)` を探してください。

Hermesは常に、スクリプトと自動生成された `hermes_tools.py` RPCスタブを、実行後にクリーンアップされる一時ステージングディレクトリに書き込みます。`strict` モードでは、スクリプトもそこで*実行されます*。`project` モードでは、セッションの作業ディレクトリで実行されます（ステージングディレクトリは `PYTHONPATH` に残るため、importは引き続き解決されます）。子プロセスは独自のプロセスグループで実行されるため、タイムアウトや中断時にクリーンに終了できます。

## execute_code vs terminal

| ユースケース | execute_code | terminal |
|----------|-------------|----------|
| 間にツール呼び出しを挟む複数ステップのワークフロー | ✅ | ❌ |
| 単純なシェルコマンド | ❌ | ✅ |
| 大きなツール出力のフィルタリング/処理 | ✅ | ❌ |
| ビルドやテストスイートの実行 | ❌ | ✅ |
| 検索結果に対するループ処理 | ✅ | ❌ |
| インタラクティブ/バックグラウンドプロセス | ❌ | ✅ |
| 環境にAPIキーが必要 | ⚠️ [パススルー](../security.md#environment-variable-passthrough)経由のみ | ✅（ほとんどがパススルーされる） |

**目安:** 呼び出しの間にロジックを挟んでHermesのツールをプログラム的に呼び出す必要があるときは `execute_code` を使います。シェルコマンド、ビルド、プロセスの実行には `terminal` を使います。

## プラットフォームサポート

コード実行は **Linux、macOS、Windows** で利用できます。Linux と macOS では、RPC チャネルに Unix ドメインソケットを使います。`AF_UNIX` が信頼できない Windows では、Hermes はサンドボックスの RPC トランスポートとして自動的にループバックの TCP ソケットにフォールバックします。リモートのターミナルバックエンド（Docker/SSH/Modal など）は代わりにファイルベースの RPC トランスポートを使い、さらにバックエンド内に Python 3 が必要です。

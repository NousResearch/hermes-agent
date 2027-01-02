---
sidebar_position: 16
title: "GeminiでHermes Agentを使う"
description: "Google AI UltraプランまたはGemini APIキーを使って、GoogleのGeminiモデルをHermes Agentで実行する — セットアップ、モデル、thinkingレベル、月間利用枠、リモートSSHでのサインイン、データに関する規約"
---

# GeminiでHermes Agentを使う [#hermes-agent-with-gemini]

Hermes Agentでは、**GoogleのGeminiモデル**を2つの方法で実行できます。

1. **Google AI Ultraプラン** — 個人のGoogleアカウントでサインインし、対象のGeminiモデルをプランのクォータで実行します。Google CloudプロジェクトもAPIキーも不要です。
2. **Gemini APIキー** — Google AI StudioのAPIキー（またはVertex AI expressモードのキー）を接続し、従量課金、有料サービスのデータガバナンス、GeminiとGemmaの完全なモデルカタログを利用します。

サービスアカウントまたはApplication Default Credentials（ADC）を使用したエンタープライズ向けのGoogle Cloud課金については、[Google Vertex AIガイド](./google-vertex.md)を参照してください。

:::info[公式の `google` プラグインで提供]
Geminiのサポート（`gemini` および `google-ai-ultra` プロバイダー。`google`、`google-gemini`、`google-ai-studio` のエイリアスを含む）は、公式の `google` プラグインとして提供され、プラグインのリリースとともに更新されます。新規インストールにはデフォルトで含まれ、既存のGeminiユーザーは自動的に移行されます。`hermes model` にGoogleが表示されない場合は、次のコマンドでインストールしてください。

```bash
hermes plugins install google
```
:::

## 認証方法を選ぶ [#choose-an-authentication-path]

| 機能 | Google AI Ultraプラン | Gemini APIキー |
|---|---|---|
| **サインイン / 認証情報** | システムブラウザーでの `Sign in with Google (AI Ultra)` | [Google AI Studio](https://aistudio.google.com/apikey)で取得した `GOOGLE_API_KEY` または `GEMINI_API_KEY` |
| **課金** | 対象の[Google AI Ultra](https://ai.dev/ultra)サブスクリプションに含まれます（Google Cloudプロジェクトは不要） | 課金が有効なGoogle Cloudプロジェクトによる従量課金 |
| **データガバナンス** | [Gemini APIの無料サービス規約](https://ai.google.dev/gemini-api/terms#unpaid-services) — プロンプト、コードのコンテキスト、ツール呼び出し、出力は、モデルの改善と人間によるレビューのためにログに記録されます。Zero Data Retentionでは**ありません** | 課金が有効なプロジェクトでは[Gemini APIの有料サービス規約](https://ai.google.dev/gemini-api/terms) |
| **モデル** | サポートされるリリースモデル（`Gemini 4 Hydrogen`、`Gemini 4 Neon`、`Gemini 4 Carbon`、`Gemini 3.5 Flash-Lite`、`Gemini Flash-Lite (Latest)`） | long decodeを含む、GeminiとGemmaの完全なカタログ |
| **利用枠** | サードパーティアプリでサポートされるすべてのGeminiモデルで共有される月間利用枠が含まれます（AI StudioやAntigravityとは別）。キャッシュされた入力トークンは割引されます | プロジェクトレベルのAPIレート制限 |
| **セッションの有効期間** | 7日ごとに再サインイン | ローテーションまたは取り消しまで |

---

## オプション1: Google AI Ultraプラン [#option-1-google-ai-ultra-plan]

個人のGoogleアカウントを使用して、**Google AI Ultraプラン**でHermes AgentからGeminiモデルを実行します。サインインのやり取りとモデルへのリクエストは、すべてあなたのマシンとGoogleの間で直接行われます。

:::info[データに関する規約]
Google AI Ultraプランで行うリクエストには、Googleの[Gemini APIの無料サービス規約](https://ai.google.dev/gemini-api/terms#unpaid-services)が適用され、プロンプト、コンテキスト、出力がモデルの改善と人間によるレビューのためにログに記録される場合があります（Zero Data Retentionなし）。有料サービスのデータガバナンスが必要な場合や機密性の高いコードベースでは、課金が有効なGoogle Cloudプロジェクトの[Gemini APIキー](#option-2-gemini-api-key)、または[Google Vertex AI](./google-vertex.md)を使用してください。
:::

### 前提条件 [#prerequisites]

- 個人のGoogleアカウントの有効な**Google AI Ultra**サブスクリプション（[Google AIのプランを見る](https://ai.dev/ultra)）。Ultra以外のサブスクリプション（Google AI Proなど）は、プランでのサインインの対象外です。
- Hermes Agentがインストールされていること（CLI、TUI、またはHermes Desktop）。

### ローカルでサインインする（CLIとDesktop） [#sign-in-locally-cli-and-desktop]

**CLI / TUI:**

```bash
hermes model
# 1. Choose "Google (Google AI Ultra plan or Gemini API key)"
# 2. Select "Sign in with Google (AI Ultra)"
# 3. Complete sign-in in your system browser and approve consent
# 4. Hermes connects your Google AI Ultra plan and preselects Gemini 4 Hydrogen
```

その後、チャットを開始します。

```bash
hermes chat
```

**Hermes Desktop:**

**Settings → Providers → Accounts** を開き（またはオンボーディング中に **Other providers** を展開し）、**Sign in with Google (AI Ultra)** を選択します。システムブラウザーでGoogleの同意画面が開きます。アクセスを承認すると、Hermesは **Google AI Ultra plan** の下に接続済みのメールアドレスを表示し、有効な間は **Using your Google AI Ultra plan** と表示します。

:::info[セキュリティと7日間のセッション有効期間]
- **認証情報の保存:** Hermesは、利用可能な場合は常に、オペレーティングシステムの認証情報ボールト（macOSキーチェーン、Windows資格情報マネージャー、またはLinux Secret Service）に認証情報を保存します。ヘッドレスのLinuxホスト、WSL、キーリングのないコンテナでは、認証情報はプロジェクトのワークスペースの外にある `0600` のファイルに保存されます。認証情報はエージェントのシェルサブプロセスから取り除かれ、ログからも除去されます。
- **7日ごとの更新:** Google AI Ultraプランのサインインの権限付与は、サインインから**7日後**に期限切れとなり、自動更新は行われません。7日間の権限付与が期限切れになると、Hermesは期限切れの権限付与を消去し、再度サインインするよう求めます。
:::

### リモートVM、コンテナ、SSHホストでサインインする [#sign-in-on-remote-vms-containers-and-ssh-hosts]

ローカルブラウザーのないリモートのLinux VM、クラウド開発環境、WSL環境、またはコンテナでHermesを実行している場合は、必ず**リモートマシン自体から**サインインを開始してください。

:::warning[ラップトップから認証情報をコピーしないでください]
ラップトップでサインインして、認証情報ファイルを `scp` などでリモートVMにコピーすることは絶対にしないでください。サインインの認証情報は、登録を行ったデバイスに暗号学的に紐づけられているため、別のマシンからコピーされた認証情報はGoogleに拒否されます。サインインは必ずリモートホスト上で開始してください。
:::

以下のいずれかの方法を選択してください。

#### 方法A: SSHポートフォワーディング（推奨） [#method-a-ssh-port-forwarding-recommended]

1. リモートホストでGoogleのサインインを開始します（`hermes model` → **Google (Google AI Ultra plan or Gemini API key)** → **Sign in with Google (AI Ultra)**）。Hermesはローカルのループバックポート（`127.0.0.1:<port>`）をバインドし、認可URLとポート番号を表示します。
2. ラップトップの別のターミナルで、その正確なポートをリモートホストに転送します。

   ```bash
   ssh -N -L <port>:127.0.0.1:<port> user@remote-vm
   ```

3. 表示された認可URLをラップトップのブラウザーで開き、同意を承認します。`127.0.0.1:<port>` へのリダイレクトはSSH経由でリモートVMにトンネリングされ、そこでHermesがローカルに交換を完了します。

#### 方法B: コールバックURLの手動貼り付け [#method-b-manual-callback-url-paste]

SSHトンネルを開けない場合（たとえば、Webターミナルや制限されたネットワークの場合）:

1. 上記と同様にリモートホストでGoogleのサインインを開始し、表示された認可URLをコピーします。
2. ローカルのブラウザーでURLを開き、同意を承認します。
3. ブラウザーは `http://127.0.0.1:<port>/...` にリダイレクトされ、接続拒否のエラーページが表示されます。リスナーはリモートホスト上にあるため、これは想定どおりの動作です。
4. **ブラウザーのアドレスバーから完全なURL**（`?code=...&state=...` のクエリパラメータを含む）をコピーし、リモートのターミナルプロンプトに貼り付けます。Hermesは `state` を検証し、リモートホストでサインインを完了します。

### リリースモデルとthinkingレベル（Google AI Ultraプラン） [#release-models-and-thinking-levels-google-ai-ultra-plan]

**Google AI Ultraプラン**のパスでは、4つのGeminiリリースモデルファミリー（5つのモデルID）を利用できます。各モデルファミリーには、サポートされる `thinking_level` の選択肢と推奨デフォルトがそれぞれあります。

| モデル | モデルID | サポートされる `thinking_level` の値 | デフォルト | コンテキストウィンドウと利用枠 |
|---|---|---|---|---|
| **Gemini 4 Hydrogen** *（デフォルト）* | `gemini-4-hydrogen` | `low`、`medium`、`high`、`xhigh` | `high` | 合計1,048,576（最大出力65,536） · 共有の月間利用枠 |
| **Gemini 4 Neon** | `gemini-4-neon` | `low`、`medium`、`high`、`xhigh` | `high` | 合計1,048,576（最大出力65,536） · 共有の月間利用枠 |
| **Gemini 4 Carbon** | `gemini-4-carbon` | `low`、`medium`、`high` | `medium` | 合計1,048,576（最大出力65,536） · 共有の月間利用枠 |
| **Gemini 3.5 Flash-Lite** | `gemini-3.5-flash-lite` | `minimal`、`low`、`medium`、`high` | `low` | 入力1,048,576 / 出力65,536 · 共有の月間利用枠 |
| **Gemini Flash-Lite (Latest)** | `gemini-flash-lite-latest` | `minimal`、`low`、`medium`、`high` | `low` | 入力1,048,576 / 出力65,536 · 共有の月間利用枠 |

これらのモデルに関する重要な詳細は次のとおりです。

- **デフォルトのセッションモデル:** 新しいセッションのデフォルトは、`high` の `Gemini 4 Hydrogen`（`gemini-4-hydrogen`）です。
- **thinkingレベルの段階:** `Gemini 4 Hydrogen` と `Gemini 4 Neon` は4段階を使用します（`high` はバランス型、`xhigh` は最大の推論。`minimal` はサポートされません）。`Gemini 4 Carbon` は3段階を使用します（`medium` はバランス型、`high` は最大の推論。`minimal` と `xhigh` はサポートされません）。`Gemini 3.5 Flash-Lite` と `Gemini Flash-Lite (Latest)` は、`minimal`（thinkingオフ）、`low`（デフォルト）、`medium`、`high` をサポートします（`xhigh` はサポートされません）。
- **バックグラウンドタスク:** Hermesは、軽量なバックグラウンドタスク（セッションのタイトルや要約など）をFlash-Lite（`gemini-3.5-flash-lite` / `gemini-flash-lite-latest`）にルーティングします。これにより、より大きなGemini 4の推論モデルよりも共有の月間利用枠の消費が少なくなります。
- **機能:** ステートレスなストリーミングツールループ、署名付き推論ステップの再生、インラインのマルチモーダル入力（画像、PDF、音声、動画）、サーバー側の `code_execution` と `url_context`、4,096トークンからの自動的な暗黙のプレフィックスキャッシュをサポートします。ユーザーごとのクォータではサポートされない機能（Google検索によるグラウンディング、サーバー側のDeep Research、File Search、画像生成、TTS）には `Gemini API key` が必要です。

### 月間利用枠、リセット、フォールバック [#monthly-allowance-reset-and-fallbacks]

- **共有の月間利用枠:** Google AI Ultraプランには、Hermes Agentやその他の参加サードパーティアプリでGemini 4モデルを試すための、別枠の月間ボーナス利用枠が含まれています。サポートされるすべてのGeminiリリースモデルは、この1つの共有の月間プールを消費します。このプールは、Google AI StudioやAntigravityで受け取る上限とは別のものです。
- **利用枠の対象となるもの:** 使用量には、入力トークン、キャッシュされた入力トークン（割引レート）、出力トークン、thoughtトークンが含まれます。大きな推論モデルは、小さなモデルよりも速く利用枠を消費します。残りの利用枠を事前に照会することはできません（クォータの残量計はありません）。上限は、共有の月間プールがHTTP `429` を返したときに判明します。
- **ローリング方式の月次リセット:** 月間利用枠は、太平洋時間の深夜0時ではなく、アカウントごとのローリング方式の月間ウィンドウで自動的に更新されます。
- **月間利用枠に達した場合（`429`）:**
  - Hermesは、自動再試行したり、黙ってプロバイダーを切り替えたりすることなく、Googleアカウント上のサポートされるすべてのGeminiモデルを正常に一時停止します。
  - Googleがリセットのタイミングを提供する場合、Hermesはリセットまでのカウントダウンを表示し、中断なく続行できるように **`Use a Gemini API key`** を提示します（[Google AI Studio](https://aistudio.google.com/apikey)。Google AI Ultraのサブスクライバーは、[Google AI Studioで毎月のGemini APIクレジットを受け取る](https://aistudio.google.com/learn/use-google-ai-plan-credits-in-ai-studio)こともできます）。
  - サポートされるすべてのGeminiモデルは1つの月間プールを共有しているため、別のGeminiモデルに切り替えても `429` が返されます。月間利用枠の通知にはアップグレードのリンクは表示されません。リセットを待つか、`Gemini API key` に切り替えてください。プランの利用枠の詳細については、Googleの[エンドユーザーガイド](https://ai.dev/connect)を参照してください。
- **1分あたりのバースト制限:** 短い1分あたり（RPM）のバースト制限は、モデルファミリーごとに適用され、月間利用枠とは別のものです。Hermesは、月間利用枠による一時停止を表示せずに、自動的にバックオフして再試行します。
- **プランの対象資格（`403` / `402`）:** Googleアカウントに有効なGoogle AI Ultraサブスクリプションがない場合（または7日間の権限付与中にサブスクリプションが失効またはダウングレードされた場合）、Hermesは **`Upgrade to Google AI Ultra`**（[https://ai.dev/ultra](https://ai.dev/ultra)）または **`Gemini API key`** を提示します。

### アカウントの管理: サインアウトと接続解除の違い [#managing-your-account-sign-out-vs-disconnect]

Hermesは、ローカルでのサインアウトと、Googleアカウントへのアクセスの取り消しを区別します。

| 操作 | CLIコマンド | 動作 |
|---|---|---|
| **`Sign out on this device`** | `hermes auth logout google-ai-ultra` | このマシン上のローカルトークンとデバイスに紐づく署名キーのみを削除します。サインインした他のデバイスは接続されたままです。 |
| **`Disconnect Google Account`** | `hermes auth disconnect google-ai-ultra` | Googleへの権限付与を取り消し、このマシン上のローカルの認証情報を削除します。 |

接続済みのアプリは、[Googleアカウントの接続](https://myaccount.google.com/connections)でいつでも確認または取り消すことができます。そこで行った取り消しは、次回のトークン更新時に有効になります。

:::note[ローカルデータはそのまま残ります]
サインアウトまたはGoogleアカウントの接続解除で削除されるのは、認証情報のみです。ローカルのHermesセッション、メモリ、スキル、設定ファイルは削除されません。これらは別途管理されます。
:::

### フォークと再配布 [#forks-and-redistributions]

公式のHermesビルドでのGoogleサインインは、Nous Researchが登録したクライアントを使用します。Hermes Agentのオープンソースのフォークや再配布版は、独自のGoogle Cloudクライアント登録が必要であり、Nous ResearchのClient IDを再利用してはなりません。フォーク独自のクライアントは、Googleが承認しない限りGoogle AI Ultraプランへのアクセスを得られません。承認されるまで、そのビルドのユーザーは引き続き[Gemini APIキー](#option-2-gemini-api-key)を使用できます。

---

## オプション2: Gemini APIキー [#option-2-gemini-api-key]

**有料サービスのデータガバナンス**、Google Cloudの従量課金、long decode（64Kトークンを超える出力）、またはGoogle AI Ultraプランの4つのリリースファミリー以外のモデルが必要な場合は、Google AI Studioの**Gemini APIキー**（またはVertex AI expressモードのキー）を使用します。

### 前提条件 [#prerequisites-1]

- **Gemini APIキー** — [aistudio.google.com/apikey](https://aistudio.google.com/apikey)で作成します。
- **課金が有効なGoogle Cloudプロジェクト** — エージェント利用には強く推奨されます。Hermesはユーザーのターンごとに複数のモデル呼び出しを行うため、Gemini APIの無料枠のクォータは、長時間実行のエージェントセッションには小さすぎます。
- **Hermesがインストールされていること** — 公式の `google` プラグイン（デフォルトで含まれます）が必要です。ネイティブGeminiプロバイダーには追加のPythonパッケージは不要です。

:::tip[環境変数の名前]
`~/.hermes/.env` に `GOOGLE_API_KEY` または `GEMINI_API_KEY` を設定してください。Hermesは `gemini` プロバイダーに対して両方の名前を確認します。
:::

### クイックスタート（Gemini APIキー） [#quick-start-gemini-api-key]

```bash
# Add your Gemini API key
echo "GOOGLE_API_KEY=..." >> ~/.hermes/.env

# Select Gemini as your provider
hermes model
# → Choose "Google (Google AI Ultra plan or Gemini API key)" → "Gemini API key"
# → Hermes checks your key tier and shows Gemini models
# → Select a model

# Start chatting
hermes chat
```

`~/.hermes/config.yaml` を直接編集したい場合は、ネイティブGemini APIのベースURLを使用します。

```yaml
model:
  default: gemini-3.8-flash
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta
```

そして `~/.hermes/.env` には:

```bash
GOOGLE_API_KEY=...
```

### ネイティブGemini API [#native-gemini-api]

推奨されるエンドポイントは次のとおりです。

```text
https://generativelanguage.googleapis.com/v1beta
```

Hermesはこのエンドポイントを検出し、ネイティブGeminiアダプターを使用して、内部のメッセージとツールループをGeminiのネイティブスキーマ（Gemini 3以降では[Interactions API](#interactions-api)、それより古いモデルでは `generateContent`）に直接変換します。

- `messages[]` → Gemini `contents[]`
- システムプロンプト → Gemini `systemInstruction`
- ツールスキーマ → Gemini `functionDeclarations`
- ツール結果 → Gemini `functionResponse` パーツ
- ストリーミング応答 → Hermesループ用のストリームチャンク

`"type": ["number", "null"]` のようなツールパラメータの型配列は、Geminiのスカラー型と `nullable` の形式に変換されます。複数の型のユニオンは、ネストされたプロパティや配列の要素も含め、`anyOf` によってすべての選択肢が保持されます。これは自動的に行われ、MCPサーバーやプロバイダーの設定を変更する必要はありません。

:::note[ツールループにおけるthought signature]
Gemini 3とGemini 4のツール使用では、Hermesは推論ステップと関数呼び出しステップに付随するthought signatureを保持し、次のターンで再生するため、複数ステップのエージェントワークフローの有効性が維持されます。
:::

### ネイティブエンドポイントを優先する [#prefer-the-native-endpoint]

GoogleはOpenAI互換のエンドポイントも公開しています。

```text
https://generativelanguage.googleapis.com/v1beta/openai/
```

Hermesのエージェントセッションでは、上記のネイティブGeminiエンドポイントを優先してください。OpenAI互換エンドポイントは、OpenAI APIの互換性が特に必要な場合に依然として有用です。

以前 `GEMINI_BASE_URL` を `/openai` のURLに設定していた場合は、それを削除するか変更してください。

```bash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta
```

GoogleホストのホストルートのベースURLは自動的に正規化されます。URLがAPIバージョンのセグメント（`v1beta`、`v1alpha`、`v1` など）で終わっていない場合、Hermesが `/v1beta` を付加するため、`GEMINI_BASE_URL=https://generativelanguage.googleapis.com` は `/v1beta` サフィックスを明記した場合と同じように動作します。同じ正規化はGemini TTSのベースURL（`tts.gemini.base_url`）にも適用されます。チャットリクエストがネイティブGeminiのパスを通るのは、ベースURLが `generativelanguage.googleapis.com` または後述のVertex AI expressホストを指している場合のみです。別のホスト上のプロキシはOpenAI互換エンドポイントとして扱われるため、`/openai` 形式のURLで設定してください。

### Interactions API [#interactions-api]

Google AI Studioでは、HermesはGemini 3以降のモデル（および `gemini-*-latest` エイリアス）を、Googleがそれらに推奨するAPIである[Interactions API](https://aistudio.google.com/docs/interactions-overview)経由で送信します。それより古いGeminiモデルとGemmaモデルは `generateContent` を使用します。

APIは、すべてのモデルに対して、またはモデルごとに自分で選択できます。

```yaml
providers:
  gemini:
    gemini_api: generate_content    # every Gemini model
    models:
      gemini-3.8-flash:
        gemini_api: interactions    # except this one
```

各設定には `interactions`、`generate_content`、または `auto`（デフォルト。上記の動作）を指定します。モデルごとの設定はプロバイダー全体の設定より優先されます。変更は次のリクエストから適用され、再起動は不要です。

HermesはInteractionsをステートレス（`store: false`）で呼び出します。サーバー側のinteractionの状態（`previous_interaction_id`）を使わずにリクエストごとに会話履歴を送信し、プロンプトキャッシュは `generateContent` と同じように機能します。データの保持とログ記録は、[Gemini API利用規約](https://ai.google.dev/gemini-api/terms)におけるあなたのティアに従います（課金が有効なAPIキーでは有料サービス規約、無料枠のキーとGoogle AI Ultraプランのサインインでは無料サービス規約）。APIキーでの `store: false` の例外はlong decode（`xhigh` 以上のeffortでのGemini 4）です。Googleはこうした複数リクエストにまたがる回答を、保存されたinteractionからのみ継続するため、それらのリクエストは `store: true` を設定し、Googleは標準の期間（有料ティアでは55日、無料ティアでは1日）それらを保持します。InteractionsはAI Studioのホスト（`generativelanguage.googleapis.com`）でのみ利用できます。Vertex AI expressやプロキシのベースURLでは常に `generateContent` が使用されます。

### Vertex AI Expressモードのキー [#vertex-ai-express-mode-keys]

Googleは、Google AI StudioとVertex AI expressモードの**両方**に `AQ.…` で始まるキーを発行しています（従来の `AIza…` 形式のStudioキーは段階的に廃止されています）。そのため、キーのプレフィックスでは対象のサーフェスを判別できなくなりました。Hermesはキーの形でルートを変更することはなく、設定されたベースURLがサーフェスを決定します。デフォルトのAI Studioホストを使う場合は、`GEMINI_API_KEY` を設定し、`GEMINI_BASE_URL` は未設定のままにします。Vertex AI expressモードのキーの場合は、`GEMINI_BASE_URL` を `https://aiplatform.googleapis.com`（`/v1beta1` の有無は問いません）に設定すると、Hermesが `publishers/google` の形式に補完します。各サーフェスは自身のキーのみを受け付けます。`403 PERMISSION_DENIED` は通常、キーとホストの組み合わせが食い違っていることを意味し、Hermesはもう一方のサーフェスを示すガイダンスを付け加えます。その他のホスト（プロキシ）上のベースURLが書き換えられることはありません。Expressキーは、サービスアカウント / ADCベースの[Vertex AIプロバイダー](./google-vertex.md)とは別物で、こちらはAPIキーを必要としません。

`global` ロケーションでのみ提供されるモデル（Gemini 4 Argon）は、`us-central1` にルーティングされる素のexpressホストからは到達できません。そうしたモデルでは、ベースURLをプロジェクトスコープの形式 `https://aiplatform.googleapis.com/v1beta1/projects/<project>/locations/global` に設定すると、Hermesが同じように `…/publishers/google` に補完します。

:::warning[既存のexpressキー利用者向けのアップグレードに関する注意]
以前のHermesリリースは `AQ.` プレフィックスを検出し、そのようなキーを自動的に `aiplatform.googleapis.com` にルーティングしていたため、ドキュメント上のセットアップは「`GEMINI_API_KEY` にexpressキーを設定し、`GEMINI_BASE_URL` は未設定のままにする」というものでした。この自動ルーティングは廃止されました。`GEMINI_BASE_URL` が未設定の場合、チャット、`hermes doctor`、TTSのすべてのリクエストはAI Studioホストに送られ、Vertexのexpressキーはそこで `403 PERMISSION_DENIED` になります。`~/.hermes/.env` に `GEMINI_BASE_URL=https://aiplatform.googleapis.com` を追加する（またはプロバイダーに `base_url` を設定する）操作を一度行い、再起動してください。
:::

### 利用可能なモデル（Gemini APIキー） [#available-models-gemini-api-key]

`hermes model` のピッカーは、Hermesのプロバイダーレジストリで管理されているGeminiモデルを表示します。`Gemini API key` での一般的な選択肢には次が含まれます。

| モデル | ID | 備考 |
|-------|----|-------|
| Gemini 4 Neon | `gemini-4-neon` | 1Mのコンテキストウィンドウ、1回のリクエストで64Kの出力（long decodeで最大1M）、`xhigh` のthinkingレベルを備えたGemini 4モデル。有料ティアのみ |
| Gemini Helium | `gemini-helium` | 1Mのコンテキストウィンドウ、`minimal` から `xhigh` までのthinkingレベル（デフォルトは `high`）、一時的なエイリアス `gemini-4-helium` |
| Gemini 4 Hydrogen | `gemini-4-hydrogen` | 日常的なコーディングとエージェント的な作業向けの高速なGemini 4モデル。Argonと同じウィンドウとlong decodeに加え、`xhigh` のthinkingレベルを備えます。無料ティアと有料ティア |
| Gemini 4 Carbon | `gemini-4-carbon` | 最も強力な推論モデル。Argonよりもターンごとに多くのthinkingを行い、ウィンドウ、long decode、価格はArgonと同じです。有料ティアのみ |
| Gemini 4 Argon | `gemini-4-argon` | フラッグシップの推論モデル。入力と出力で共有の1Mウィンドウ、最大1M出力トークンのlong decode |
| Gemini 3.8 Flash | `gemini-3.8-flash` | 長期的なエージェント作業やコーディング作業向けの、推奨されるデフォルトのFlashモデル |
| Gemini 3.7 Flash | `gemini-3.7-flash` | 速度、性能、マルチモーダル理解のバランス |
| Gemini 3.1 Pro Preview | `gemini-3.1-pro-preview` | 推論、数学、コーディングのモデル |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` | 軽量なタスク向けの最速かつ最低コストのオプション |

:::warning[Gemini 2.5の非推奨化（12月1日）]
Googleは**12月1日**にGemini 2.5のチャットモデルを非推奨にします。`config.yaml` または補助タスクの上書きがまだGemini 2.5モデルを参照している場合は、現在の代替モデルに移行してください。

- `gemini-2.5-pro` → `gemini-3.8-flash`（または `gemini-4-hydrogen` / `gemini-4-carbon`）
- `gemini-2.5-flash` → `gemini-3.5-flash-lite`（または `gemini-3.8-flash`）
:::

モデルの利用可否は時間とともに変化します。モデルが消えたり、あなたのキーで有効化されていない場合は、`hermes model` を再度実行し、現在のリストから1つ選んでください。

:::info[モデルID]
Googleを直接使用する場合は、`google/gemini-3.8-flash` のようなOpenRouterスタイルのIDではなく、`gemini-3.8-flash` や `gemini-4-hydrogen` のようなGeminiのネイティブモデルIDを使用してください。
:::

### Gemini 4のReasoning effortとlong decode（APIキー） [#gemini-4-reasoning-effort-and-long-decode-api-key]

`Gemini API key` では、Gemini 4 ArgonとGemini 4 Carbonは常にthinkingを行います。Hermesはreasoning effort（`/reasoning`、`agent.reasoning_effort`）を `thinkingLevel` にマッピングします。

| Hermesのeffort | `thinkingLevel` | 合計出力バジェット |
|---------------|-----------------|---------------------|
| `none`、`minimal`、`low` | `low`（`none` ではthoughtは非表示） | リクエストごとの上限 |
| `medium`（Googleのデフォルト） | `medium` | リクエストごとの上限 |
| `high` | `high` | リクエストごとの上限 |
| `xhigh` | `high` | 262,144トークン（long decode） |
| `max`、`ultra` | `high` | 1,048,576トークンから入力を引いた値（long decode） |

Gemini 4 HydrogenとGemini 4 Neonには4番目のレベル `xhigh` があります。HydrogenとNeonでは、Hermesは `xhigh`、`max`、`ultra` のeffortに対して `xhigh` を送信し、出力バジェットは上記と同じです。HydrogenとNeonに対するGoogleのデフォルトレベルは `high` です。

Gemini Helium（`gemini-helium`、一時的なエイリアスは `gemini-4-helium`）は、`minimal`、`low`、`medium`、`high`（Googleのデフォルト）、`xhigh` の5つのレベルをサポートします。Argon、Carbon、Hydrogen、Neon（`minimal` を拒否し、`low` にとどまる）とは異なり、Hermesは `none` と `minimal` を `minimal` にマッピングし（`none` ではthoughtは非表示）、`xhigh`、`max`、`ultra` に対して `xhigh` を送信します。

long decodeを使わない場合、1回のリクエストはストリーミング時に65,536出力トークン（非ストリーミング時は32,768）で停止し、これにはthinkingも含まれます。`xhigh` または `max` では、Hermesは `maxOutputTokens` を引き上げ、リクエストがバジェットを残したままリクエストごとの上限に達した場合（`finishReason: CONTINUATION`）、モデルが完了するまでGoogleの `continuationToken` を付けて同じリクエストを再送信します。これらのホップは1つの応答に結合されます。

ホップをまたぐ使用量は、Googleの課金方法に従って報告されます。各ホップはプロンプトとそれまでの出力を再度読み込むため、合計された入力数は実際のコンテキストよりもはるかに大きくなります。Hermesは合計値で料金を計算しますが、コンテキスト圧縮とコンテキストメーターには最初のホップのプロンプトサイズを渡すため、long decodeのターンが早期の圧縮を引き起こすことはありません。long decodeはネイティブのAPIキーエンドポイント（AI StudioとVertex AI express）でのみ実行されます。Googleの `/openai` 互換エンドポイント、OpenRouter、[Vertex AIプロバイダー](./google-vertex.md)では、リクエストごとの上限で停止します。

### 最新エイリアス [#latest-aliases]

GoogleはGeminiモデルファミリー向けに、参照先が移動するエイリアスを公開しています。`gemini-pro-latest`、`gemini-flash-latest`、`gemini-flash-lite-latest` を使うと、Hermesの設定を変更せずに、Googleが基盤となるモデルを自動的に進化させられます。新しいモデルで異なる料金が導入された場合、APIキーの利用料金に影響する可能性があることに注意してください。

| エイリアス | 現在の追跡対象 | 備考 |
|-------|------------------|-------|
| `gemini-pro-latest` | 最新のGemini Proモデル | Googleの現在のProデフォルトを使いたい場合に最適 |
| `gemini-flash-latest` | 最新のGemini Flashモデル | Googleの現在のFlashデフォルトを使いたい場合に最適 |
| `gemini-flash-lite-latest` | 最新のGemini Flash-Liteモデル | Google AI UltraプランとGemini APIキーの両方で利用可能 |

```yaml
model:
  default: gemini-pro-latest
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta
```

厳密な再現性が必要な場合は、`gemini-4-hydrogen` や `gemini-3.8-flash` のような明示的なモデルIDを優先してください。

### Gemini API経由のGemma [#gemma-via-the-gemini-api]

GoogleはGemmaモデルもGemini API経由で公開しています（`Gemini API key` のみ。Google AI Ultraプランのパスでは利用できません）。HermesはこれらをGoogleモデルとして認識しますが、新規ユーザーが長時間実行のエージェントセッションに評価ティアのモデルを誤って選択しないように、非常にスループットの低いGemmaエントリをデフォルトのモデルピッカーから隠しています。

有用な評価用IDには次が含まれます。

| モデル | ID | 備考 |
|-------|----|-------|
| Gemma 4 31B IT | `gemma-4-31b-it` | より大きなGemmaモデル。互換性と品質の評価に有用 |
| Gemma 4 26B A4B IT | `gemma-4-26b-a4b-it` | 利用可能な場合、より小さなアクティブパラメータのバリアント |

これらのモデルは、Gemini APIキー上の評価オプションとして扱うのが最適です。GoogleのGemma APIの料金は無料枠のみで、利用上限は本番のGeminiモデルと比べて低いため、Hermesエージェントの持続的な利用は通常、有料のGeminiモデル、セルフホスト型のデプロイ、または適切なクォータを持つ別のプロバイダーに移行すべきです。

Gemma 4はデフォルトでthinkingを行い、2つのthinkingレベルのみを受け付けます。Hermesは `/reasoning none`、`minimal`、`low`、`medium` を、thoughtトークンを消費しない `minimal` に、`high` 以上を `high` にマッピングします。

ピッカーから隠されているGemmaモデルを使用するには、直接設定します。

```yaml
model:
  default: gemma-4-31b-it
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta
```

---

## セッション中のモデル切り替え [#switching-models-mid-session]

会話中に `/model` コマンドを使用すると、設定済みのプロバイダー上のモデルを切り替えられます。

```text
/model gemini-4-hydrogen
/model gemini-4-neon
/model gemini-4-carbon
/model gemini-3.5-flash-lite
/model gemini-flash-lite-latest
/model gemini-3.8-flash
```

まだGoogleを設定していない場合は、セッションを終了して先に `hermes model` を実行してください。`/model` は、すでに設定済みのプロバイダーとモデルの間で切り替えます。新しいサインインを開始したり、新しいAPIキーを収集したりすることはありません。

## 診断 [#diagnostics]

```bash
hermes doctor
```

doctorは、Googleのサインイン認証情報または `GOOGLE_API_KEY` / `GEMINI_API_KEY` が解決できるかどうか、そして設定されたプロバイダーの準備ができているかどうかを確認します。

## ゲートウェイ（メッセージングプラットフォーム） [#gateway-messaging-platforms]

Geminiは、すべてのHermesゲートウェイプラットフォーム（Telegram、Discord、Slack、WhatsApp、LINE、Feishuなど）で機能します。先に**Google AI Ultraプラン**または**Gemini APIキー**のいずれかを設定し、通常どおりゲートウェイを起動します。

```bash
hermes gateway setup
hermes gateway start
```

ゲートウェイは `config.yaml` を読み取り、同じGeminiプロバイダー設定を使用します。

## トラブルシューティング [#troubleshooting]

### Google AI Ultraプランで月間利用枠に達した（`429`） [#monthly-allowance-reached-on-google-ai-ultra-plan-429]

サードパーティアプリでのGoogle AI Ultraの月間利用枠に達しました。サポートされるすべてのGeminiモデルはこの共有の月間利用枠を使用するため、Google AI Ultraプランで別のGeminiモデルに切り替えても `429` が返されます。

- ローリング方式の月間利用枠がリセットされるのを待つか、
- **`Gemini API key`**（[aistudio.google.com/apikey](https://aistudio.google.com/apikey)）に切り替えて中断なく続行します（Google AI Ultraのサブスクライバーは、[Google AI Studioで毎月のGemini APIクレジットを受け取る](https://aistudio.google.com/learn/use-google-ai-plan-credits-in-ai-studio)こともできます）。

### プランが対象外（`403` / `402`） [#plan-not-eligible-403--402]

Google AI Ultraプランのサインインには、サインインした個人のGoogleアカウントに有効な**Google AI Ultra**サブスクリプションが必要です。サブスクリプションが別のティアである、失効している、または7日間の権限付与中にダウングレードされた場合は、[https://ai.dev/ultra](https://ai.dev/ultra)からアップグレードするか、代わりに **`Gemini API key`** を設定してください。

### 7日後にセッションが期限切れになった [#session-expired-after-7-days]

Google AI Ultraプランの権限付与は、サインインから7日後に期限切れとなり、自動更新は行われません。`hermes model` → **Google (Google AI Ultra plan or Gemini API key)** → **Sign in with Google (AI Ultra)** を再度実行する（またはHermes Desktopの設定から再サインインする）と、さらに7日間アクセスを更新できます。

### 認証情報をリモートVMにコピーした後にサインインが失敗する [#sign-in-fails-after-copying-credentials-to-a-remote-vm]

認証情報は、サインインが完了したマシンに紐づけられています。リモートVM上のコピーされた認証情報ファイルを削除し、[SSHポートフォワーディングまたはコールバックURLの手動貼り付け](#sign-in-on-remote-vms-containers-and-ssh-hosts)を使用して、リモートホスト上で直接サインインを実行してください。

### リージョンがサポートされていない（`400`） [#region-not-supported-400]

Gemini APIへのアクセスは、すべてのリージョンで利用できるわけではありません。お住まいの地域がサポートされているかどうかは、[Googleの利用可能なリージョン](https://ai.google.dev/gemini-api/docs/available-regions)で確認してください。

### 「Gemini native client requires an API key」 [#gemini-native-client-requires-an-api-key]

`Gemini API key` のパスを使用しているときに、Hermesが使用可能なAPIキーを見つけられませんでした。次のいずれかを `~/.hermes/.env` に追加してください。

```bash
GOOGLE_API_KEY=...
# or
GEMINI_API_KEY=...
```

その後、`hermes model` を再度実行してください。

### 「This Google API key is on the free tier」 [#this-google-api-key-is-on-the-free-tier]

Hermesはセットアップ中にGemini APIキーをプローブします。ツール使用、再試行、圧縮、補助タスクには複数のモデル呼び出しが必要なため、無料枠のクォータはわずか数ターンのエージェント操作で枯渇する場合があります。

キーに紐づくGoogle Cloudプロジェクトで課金を有効化し、必要に応じてキーを再生成してから、`hermes model` を再度実行してください。または、対象のサブスクリプションをお持ちの場合は、**Google AI Ultraプラン**でサインインしてください。

### 「404 model not found」 [#404-model-not-found]

選択したモデルは、あなたのアカウント、リージョン、またはキーで利用できません。`hermes model` を再度実行し、現在のリストからサポートされるモデルを選んでください。

### `hermes model` にGemmaモデルが表示されない [#gemma-model-is-not-shown-in-hermes-model]

Hermesは、スループットの低いGemmaモデルをデフォルトでピッカーから隠します。`Gemini API key` で意図的に評価したい場合は、`~/.hermes/config.yaml` でモデルIDを直接設定してください。

### Gemmaで「429 quota exceeded」 [#429-quota-exceeded-on-gemma]

Gemini API経由で公開されるGemmaモデルは評価に有用ですが、そのGemini API無料枠の上限は低いです。互換性テストに使用し、その後、持続的なエージェントセッションには有料のGeminiモデル、Google AI Ultraプラン、または別のプロバイダーに切り替えてください。

### OpenAI互換エンドポイントが設定されている [#openai-compatible-endpoint-is-configured]

`~/.hermes/.env` で次を確認してください。

```bash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

ネイティブエンドポイントに変更するか、オーバーライドを削除してください。

```bash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta
```

### ツール呼び出しがスキーマエラーで失敗する [#tool-calling-fails-with-schema-errors]

Hermesをアップグレードし、`hermes model` を再実行してください。ネイティブGeminiアダプターは、Geminiのより厳格な関数宣言形式に合わせてツールスキーマをサニタイズします。古いビルドやカスタムエンドポイントではそうでない場合があります。

## 関連 [#related]

- [AIプロバイダー](../integrations/providers.md)
- [Google Vertex AI](./google-vertex.md) — Google CloudのサービスアカウントまたはADCを使用したGemini
- [設定](../user-guide/configuration.mdx)
- [フォールバックプロバイダー](../user-guide/features/fallback-providers.md)
- [AWS Bedrock](./aws-bedrock.md) — AWS認証情報を使用したネイティブなクラウドプロバイダー連携

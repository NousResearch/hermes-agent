---
sidebar_position: 15
title: "MiniMax OAuth"
description: "ブラウザ OAuth で MiniMax にログインし、API キー不要で Hermes Agent から MiniMax-M2.7 モデルを使う"
---

# MiniMax OAuth

Hermes Agent は、[MiniMax ポータル](https://www.minimax.io) と同じクレデンシャルを使ったブラウザベースの OAuth ログインフローを通じて **MiniMax** をサポートします。API キーやクレジットカードは不要です。一度ログインすれば、Hermes が自動的にセッションを更新します。

トランスポートは `anthropic_messages` アダプターを再利用します（MiniMax は `/anthropic` で Anthropic Messages 互換のエンドポイントを公開しています）。そのため、既存のツールコール、ストリーミング、コンテキスト機能はアダプターを一切変更せずに動作します。

## 概要

| 項目 | 値 |
|------|-----|
| プロバイダー ID | `minimax-oauth` |
| 表示名 | MiniMax (OAuth) |
| 認証タイプ | ブラウザ OAuth（PKCE リダイレクトフロー） |
| トランスポート | Anthropic Messages 互換（`anthropic_messages`） |
| モデル | `MiniMax-M2.7`、`MiniMax-M2.7-highspeed` |
| グローバルエンドポイント | `https://api.minimax.io/anthropic` |
| 中国エンドポイント | `https://api.minimaxi.com/anthropic` |
| 必要な環境変数 | なし（`MINIMAX_API_KEY` はこのプロバイダーでは**使用されません**） |

## 前提条件

- Python 3.9+
- Hermes Agent がインストールされていること
- [minimax.io](https://www.minimax.io)（グローバル）または [minimaxi.com](https://www.minimaxi.com)（中国）の MiniMax アカウント
- ローカルマシンで利用可能なブラウザ（またはリモートセッション用に `--no-browser` を使用）

## クイックスタート

```bash
# Launch the provider and model picker
hermes model
# → Select "MiniMax (OAuth)" from the provider list
# → Hermes opens your browser to the MiniMax authorization page
# → Approve access in the browser
# → Select a model (MiniMax-M2.7 or MiniMax-M2.7-highspeed)
# → Start chatting

hermes
```

初回ログイン後、クレデンシャルは `~/.hermes/auth.json` 配下に保存され、各セッションの前に自動的に更新されます。

## 手動でのログイン

モデルピッカーを経由せずにログインをトリガーできます:

```bash
hermes auth add minimax-oauth
```

### 中国リージョン

アカウントが中国プラットフォーム（`minimaxi.com`）にある場合は、代わりに API キーベースの `minimax-cn` プロバイダーを使用してください — `minimax-cn` は `auth_type="api_key"` のみで登録されています（OAuth フローはありません）。`MINIMAX_CN_API_KEY`（および必要に応じて `MINIMAX_CN_BASE_URL`）を直接設定してください:

```bash
echo 'MINIMAX_CN_API_KEY=your-key' >> ~/.hermes/.env
```

### リモート / ヘッドレスセッション

ブラウザが利用できないサーバーやコンテナでは:

```bash
hermes auth add minimax-oauth --no-browser
```

Hermes は検証用 URL とユーザーコードを出力します。任意のデバイスで URL を開き、プロンプトが表示されたらコードを入力してください。

## OAuth フロー

Hermes は MiniMax の OAuth エンドポイントに対して PKCE ブラウザ OAuth フローを実装しています:

1. Hermes が PKCE verifier / challenge のペアとランダムな state 値を生成します。
2. challenge を付けて `{base_url}/oauth/code` に POST し、`user_code` と `verification_uri` を受け取ります。
3. ブラウザが `verification_uri` を開きます。プロンプトが表示されたら `user_code` を入力します。
4. Hermes はトークンが到着するまで（または期限が過ぎるまで）`{base_url}/oauth/token` をポーリングします。
5. トークン（`access_token`、`refresh_token`、有効期限）が `~/.hermes/auth.json` の `minimax-oauth` キー配下に保存されます。

トークンの更新（標準的な OAuth `refresh_token` グラント）は、アクセストークンの有効期限が 60 秒以内になったときに、各セッション開始時に自動的に実行されます。

## ログイン状態の確認

```bash
hermes doctor
```

`◆ Auth Providers` セクションには次のように表示されます:

```
✓ MiniMax OAuth  (logged in, region=global)
```

または、ログインしていない場合:

```
⚠ MiniMax OAuth  (not logged in)
```

## モデルの切り替え

```bash
hermes model
# → Select "MiniMax (OAuth)"
# → Pick from the model list
```

または、モデルを直接設定します:

```bash
hermes config set model.default MiniMax-M2.7
hermes config set model.provider minimax-oauth
```

## 設定リファレンス

ログイン後、`~/.hermes/config.yaml` には次のようなエントリが含まれます:

```yaml
model:
  default: MiniMax-M2.7
  provider: minimax-oauth
  base_url: https://api.minimax.io/anthropic
```

### リージョンエンドポイント

| プロバイダー id | ポータル | 推論エンドポイント |
|-------------|--------|-------------------|
| `minimax-oauth`（グローバル） | `https://api.minimax.io` | `https://api.minimax.io/anthropic` |
| `minimax-cn`（中国） | `https://api.minimaxi.com` | `https://api.minimaxi.com/anthropic` |

### プロバイダーエイリアス

次のすべては `minimax-oauth` に解決されます:

```bash
hermes chat --provider minimax-oauth    # canonical
hermes chat --provider minimax-portal   # alias
hermes chat --provider minimax-global   # alias
hermes chat --provider minimax_oauth    # alias (underscore form)
```

## 環境変数

`minimax-oauth` プロバイダーは `MINIMAX_API_KEY` や `MINIMAX_BASE_URL` を**使用しません**。これらの変数は、API キーベースの `minimax` および `minimax-cn` プロバイダー専用です。

| 変数 | 効果 |
|----------|--------|
| `MINIMAX_API_KEY` | `minimax` プロバイダーのみで使用 — `minimax-oauth` では無視される |
| `MINIMAX_CN_API_KEY` | `minimax-cn` プロバイダーのみで使用 — `minimax-oauth` では無視される |

`minimax-oauth` をアクティブなプロバイダーとして使うには、`config.yaml` で `model.provider: minimax-oauth` を設定する（ガイド付きの手順には `hermes setup` を使用）か、1 回の実行に限って `--provider minimax-oauth` を渡してください:

```bash
hermes chat --provider minimax-oauth
```

## モデル

| モデル | 最適な用途 |
|-------|----------|
| `MiniMax-M2.7` | 長コンテキスト推論、複雑なツールコール |
| `MiniMax-M2.7-highspeed` | より低レイテンシ、軽量タスク、補助的な呼び出し |

両モデルとも最大 200,000 トークンのコンテキストをサポートします。

`MiniMax-M2.7` は、`minimax-oauth` がプライマリプロバイダーである場合、ビジョンおよび委譲タスクの補助モデルとしても自動的に使用されます。

## トラブルシューティング

### トークンの有効期限切れ — 自動で再ログインされない

Hermes は、アクセストークンの有効期限が 60 秒以内であれば、各セッション開始時にトークンを更新します。アクセストークンがすでに有効期限切れの場合（例えば長時間オフラインだった後など）、更新は次のリクエスト時に自動的に行われます。更新が `refresh_token_reused` または `invalid_grant` で失敗した場合、Hermes はそのセッションを再ログインが必要としてマークします。

更新の失敗が終端的なもの（HTTP 4xx、`invalid_grant`、取り消された grant など）である場合、Hermes はリフレッシュトークンを無効としてマークし、失敗が確定した交換を繰り返さないようにローカルで隔離します。エージェントは「re-authentication required」というメッセージを 1 回だけ表示し、再ログインするまでは邪魔をしません。

**対処:** `hermes auth add minimax-oauth` を再実行して、新しいログインを開始してください。隔離は次の交換が成功した時点で解除されます。

### 認可がタイムアウトした

デバイスコードフローには有限の有効期限ウィンドウがあります。時間内にログインを承認しないと、Hermes はタイムアウトエラーを発生させます。

**対処:** `hermes auth add minimax-oauth`（または `hermes model`）を再実行してください。フローが最初からやり直されます。

### state の不一致（CSRF の可能性）

Hermes は、認可サーバーから返された `state` 値が送信したものと一致しないことを検出しました。

**対処:** ログインを再実行してください。それでも続く場合は、OAuth レスポンスを変更しているプロキシやリダイレクトがないか確認してください。

### リモートサーバーからのログイン

`hermes` がブラウザウィンドウを開けない場合は、`--no-browser` を使用してください:

```bash
hermes auth add minimax-oauth --no-browser
```

Hermes が URL とコードを出力します。任意のデバイスで URL を開き、そこでフローを完了してください。

### 実行時の「Not logged into MiniMax OAuth」エラー

認証ストアに `minimax-oauth` のクレデンシャルがありません。まだログインしていないか、クレデンシャルファイルが削除されています。

**対処:** `hermes model` を実行して MiniMax (OAuth) を選択するか、`hermes auth add minimax-oauth` を実行してください。

### 「Provider 'minimax-oauth' is set in config.yaml but no credentials were found」

メインエージェントまたは補助タスク（圧縮、ビジョンなど）が `minimax-oauth` に固定されているのに、認証ストアにログイン情報がありません。OAuth プロバイダーには `MINIMAX_API_KEY` のような環境変数はありません — `MINIMAX_API_KEY` は通常の API キー方式の `minimax` プロバイダー用です。

**対処:** `hermes auth add minimax-oauth` を実行してサインインするか、そのプロバイダーを API キー付きの `minimax` に切り替えてください。

## ログアウト

保存された MiniMax OAuth のクレデンシャルを削除するには:

```bash
hermes auth logout minimax-oauth
```

## 関連項目

- [AI Providers reference](../integrations/providers.md)
- [Environment Variables](../reference/environment-variables.md)
- [Configuration](../user-guide/configuration.mdx)
- [hermes doctor](../reference/cli-commands.md)

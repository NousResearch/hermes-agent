---
title: "QQ Bot"
description: "QQ Bot は Hermes コアから、デフォルトでインストールされる公式プラグイン qqbot に移行しました"
---

# QQ Bot

[QQ Bot](https://q.qq.com) ゲートウェイプラットフォーム（公式 QQ Bot API v2: C2C、グループの @ メンション、ギルドとダイレクトメッセージ、音声の文字起こし）は、Hermes コアに含まれなくなりました。Nous Research がメンテナンスする [NousResearch/hermes-official-plugins](https://github.com/NousResearch/hermes-official-plugins/tree/main/qqbot) の公式プラグイン `qqbot` として提供され、完全なセットアップガイドもそちらにあります。

## インストール

何もする必要はありません。`qqbot` プラグインはすべての Hermes ホームに自動的にインストールされ、`QQ_APP_ID` と `QQ_CLIENT_SECRET` が設定されるまで待機状態のままです。再インストールする場合（`hermes plugins remove qqbot` の後など）は、次を実行します。

```bash
hermes plugins install qqbot
```

プラグインはエージェントごとにインストールされます。別のエージェントには `hermes -p <profile> plugins install qqbot` を使用してください。その後ゲートウェイを再起動すると、このプラットフォームが利用できるようになります。

名前はすべて以前と同じです。`QQ_*` / `QQBOT_*` 環境変数（`QQ_APP_ID`、`QQ_CLIENT_SECRET`、`QQ_ALLOWED_USERS`、`QQBOT_HOME_CHANNEL` など）、`config.yaml` の `platforms.qqbot` ブロック、`qqbot` プラットフォーム名、`hermes-qqbot` ツールセット（プラグインがプラットフォームを登録すると再び解決されます）は変わりません。

:::info[QQ Bot を同梱していたリリースからのアップグレード]
何もする必要はありません。すでに QQ Bot を使用していたすべてのエージェント（`.env` に `QQ_APP_ID` と `QQ_CLIENT_SECRET` がある、`platforms.qqbot.extra` に `app_id` と `client_secret` がある、`config.yaml` で `platforms.qqbot` が有効、あるいは別のプラットフォームに `hermes-qqbot` ツールセットが指定されている）には、`hermes update` の実行時、またはエージェントの初回実行時（CLI またはゲートウェイの起動時。`security.allow_lazy_installs` の設定に従います）に、カタログからプラグインが自動的にインストールされます。失敗した場合は間隔を空けて再試行され、`hermes update` は常に再試行します。いずれの場合も、インストールはエージェントごとに 1 回だけです。後でプラグインを削除した場合（`hermes plugins remove qqbot`）、削除されたままになります。これには、QQ Bot がコアから移行する前に Hermes がデフォルトでインストールしていた待機状態のコピーも含まれます。それを削除していた場合、更新後の QQ Bot は無効になり、起動時にその旨と、元に戻すためのコマンド（`hermes plugins install qqbot`）が表示されます。
:::

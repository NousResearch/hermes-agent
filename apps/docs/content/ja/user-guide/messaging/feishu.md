---
sidebar_position: 11
title: "Feishu / Lark"
description: "Feishu / Lark は Hermes コアから公式プラグイン feishu に移行しました"
---

# Feishu / Lark

[Feishu / Lark](https://open.feishu.cn/) ゲートウェイプラットフォームと、そのドキュメントコメント用ツール（`feishu_doc_read`、`feishu_drive_list_comments`、`feishu_drive_list_comment_replies`、`feishu_drive_reply_comment`、`feishu_drive_add_comment`）は、Hermes コアに含まれなくなりました。[NousResearch/hermes-official-plugins](https://github.com/NousResearch/hermes-official-plugins/tree/main/feishu) の公式プラグイン `feishu` として提供され、完全なセットアップガイド（WebSocket モードと Webhook モード、QR オンボーディング、グループポリシー、ドキュメントコメント、会議への招待）もそちらにあります。

## インストール

すでに Feishu を使用していたエージェントには、アップグレード時に `feishu` プラグインが自動的にインストールされます（下記参照）。それ以外の場合は、次のコマンドでインストールするか、`hermes gateway setup` で Feishu / Lark を選択してください。後者ではインストールも自動で行われます。

```bash
hermes plugins install feishu
```

プラグインはエージェントごとにインストールされます。別のエージェントには `hermes -p <profile> plugins install feishu` を使用してください。`FEISHU_APP_ID` と `FEISHU_APP_SECRET`（または `platforms.feishu` の `app_id` / `app_secret`）が設定されるまで、プラグインは待機状態のままです。それまでゲートウェイは Feishu アダプターを起動せず、`feishu_doc` / `feishu_drive` ツールもモデルに提供されません。認証情報を設定すると、次のセッションからツールが表示されます。その後ゲートウェイを再起動すると、このプラットフォームが利用できるようになります。

名前はすべて以前と同じです。`FEISHU_*` 環境変数（`FEISHU_APP_ID`、`FEISHU_APP_SECRET`、`FEISHU_DOMAIN`、`FEISHU_CONNECTION_MODE`、`FEISHU_ENCRYPT_KEY`、`FEISHU_VERIFICATION_TOKEN`、`FEISHU_HOME_CHANNEL` など）、`config.yaml` の `platforms.feishu` ブロック、`feishu_comment_rules.json`、`feishu_doc` / `feishu_drive` ツールセット、ツール名は変わりません。

:::info[Feishu / Lark を同梱していたリリースからのアップグレード]
何もする必要はありません。すでに Feishu を使用していたすべてのエージェント（`.env` に `FEISHU_APP_ID` と `FEISHU_APP_SECRET` がある、`config.yaml` で `platforms.feishu` が有効または `app_id` を持つ、あるいは別のプラットフォームに `feishu_doc` / `feishu_drive` / `hermes-feishu` ツールセットが指定されている）には、`hermes update` の実行時、またはエージェントの初回実行時（CLI またはゲートウェイの起動時。`security.allow_lazy_installs` の設定に従います）に、カタログからプラグインが自動的にインストールされます。失敗した場合は間隔を空けて再試行され、`hermes update` は常に再試行します。いずれの場合も、インストールはエージェントごとに 1 回だけです。後でプラグインを削除した場合（`hermes plugins remove feishu`）、削除されたままになります。

例外が 1 つあります。`plugins.isolation: host` を設定しているエージェントは、カタログのプラグインをプラグインホストで読み込みますが、そこではプラットフォームアダプターを実行できません。プラグインはインストールされますが、そのエージェントがプラグインをプロセス内で読み込むようになるまで Feishu は無効のままです。アップグレード時の通知にもその旨が示されます。
:::

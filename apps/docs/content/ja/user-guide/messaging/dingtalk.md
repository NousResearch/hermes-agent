---
sidebar_position: 10
title: "DingTalk"
description: "DingTalk は Hermes コアから Hermes Labs プラグイン dingtalk に移行しました"
---

# DingTalk

:::warning[Hermes Labs プラグイン]
DingTalk は現在 Hermes Labs プラグインです。Nous Research が開発していますが、サポート対象外で、今後メンテナンスされない可能性が高いものです。コミュニティからの修正は歓迎します。
:::

[DingTalk](https://www.dingtalk.com/) ゲートウェイプラットフォーム（Stream Mode ボット、AI Cards、QR コードによるセットアップ）は、Hermes コアに含まれなくなりました。[NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/dingtalk) の `dingtalk` プラグインとして提供され、完全なセットアップガイドもそちらにあります。

## インストール

```bash
hermes plugins install dingtalk
```

プラグインを有効にするか尋ねられたら yes と答えてください（または `--enable` を付けます）。プラグインはエージェントごとにインストールされます。別のエージェントには `hermes -p <profile> plugins install dingtalk` を使用してください。その後ゲートウェイを再起動すると、このプラットフォームが利用できるようになります。

名前はすべて以前と同じです。`DINGTALK_*` 環境変数（`DINGTALK_CLIENT_ID`、`DINGTALK_CLIENT_SECRET`、`DINGTALK_ALLOWED_USERS`、`DINGTALK_HOME_CHANNEL` など）、`config.yaml` の `platforms.dingtalk` ブロック、cron と Webhook の配信で使う `dingtalk` プラットフォーム名、`hermes-dingtalk` ツールセットは変わりません。

:::info[DingTalk を同梱していたリリースからのアップグレード]
`config.yaml` が移行前のものであるエージェントでは、何もする必要はありません。すでに DingTalk を使用していたエージェント（`.env` に `DINGTALK_CLIENT_ID` と `DINGTALK_CLIENT_SECRET` がある、または `config.yaml` で `platforms.dingtalk` が有効）には、`hermes update` の実行時、またはエージェントの初回実行時（CLI またはゲートウェイの起動時。`security.allow_lazy_installs` の設定に従います）に、カタログからプラグインが自動的にインストールされます。失敗した場合は間隔を空けて再試行され、`hermes update` は常に再試行します。これはエージェントごとに 1 回だけ行われます。後でプラグインを削除した場合（`hermes plugins remove dingtalk`）、削除されたままになります。Webhook のみのエージェント（cron 配信用の `DINGTALK_WEBHOOK_URL`）も、DingTalk を使用しているものとして扱われます。

アップグレード後に DingTalk をセットアップしたエージェントには、何もインストールされません。Hermes Labs のコードはユーザーが求めたときにのみインストールされるため、エージェントとゲートウェイは `hermes plugins install dingtalk` を案内する 1 行を表示します。これを実行し、プラグインを有効にするか尋ねられたら yes と答えてください（デフォルトは no です。後から `hermes plugins enable dingtalk` で有効にできます）。ダッシュボードとデスクトップ版の Channels ページでは、追加できるプラットフォームの一覧に Hermes Labs のプラットフォームは表示されません。ただし、プラグインを有効にして読み込むと DingTalk がそこに表示され、ほかのチャンネルと同じように設定できます。

「移行前のもの」とは、エージェントの `config.yaml` のスキーマ番号（`_config_version`）が 55 未満であるか、55 に達した時点で DingTalk の使用が記録されていたことを意味します。DingTalk の設定が `.env` にしかなく、`config.yaml` に番号がないエージェントは、新規セットアップとみなされます。アップグレード前にゲートウェイが DingTalk を動かしていたことがゲートウェイ自身の記録からわかる場合は、プラグインがインストールされます。記録がない場合は代わりにコマンドが案内されるので、`hermes plugins install dingtalk` を実行してください。

例外が 1 つあります。`plugins.isolation: host` を設定しているエージェントは、カタログのプラグインをプラグインホストで読み込みますが、そこではプラットフォームアダプターを実行できません。プラグインはインストールされますが、そのエージェントがプラグインをプロセス内で読み込むようになるまで DingTalk は無効のままです。変更すべき設定はアップグレード時の通知に示されます。
:::

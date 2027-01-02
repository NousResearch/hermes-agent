---
sidebar_position: 8
sidebar_label: "SMS (Twilio)"
title: "SMS (Twilio)"
description: "SMS (Twilio) は Hermes コアから Hermes Labs プラグイン sms に移行しました"
---

# SMS (Twilio)

:::warning[Hermes Labs プラグイン]
SMS (Twilio) は現在 Hermes Labs プラグインです。Nous Research が開発していますが、サポート対象外で、今後メンテナンスされない可能性が高いものです。コミュニティからの修正は歓迎します。
:::

Hermes は、自分の [Twilio](https://www.twilio.com/) 番号でテキストメッセージに応答できます。署名付きの受信 Webhook で受け取り、Twilio REST API で返信します。この機能は Hermes コアに含まれなくなりました。[NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/sms) の `sms` プラグインとして提供され、完全なセットアップガイドもそちらにあります。

## インストール

```bash
hermes plugins install sms
```

プラグインを有効にするか尋ねられたら yes と答えてください（または `--enable` を付けます）。プラグインはエージェントごとにインストールされます。別のエージェントには `hermes -p <profile> plugins install sms` を使用してください。

名前はすべて以前と同じです。`TWILIO_*` と `SMS_*` の環境変数（`TWILIO_ACCOUNT_SID`、`TWILIO_AUTH_TOKEN`、`TWILIO_PHONE_NUMBER`、`SMS_WEBHOOK_URL`、`SMS_ALLOWED_USERS`、`SMS_HOME_CHANNEL` など）、`config.yaml` の `platforms.sms` ブロック、cron と `hermes send` で使う `sms` プラットフォーム名、`hermes-sms` ツールセットは変わりません。オプションの [telephony スキル](../../reference/skills-catalog.md)は引き続き同じ `TWILIO_*` 認証情報を共有し、このプラグインを必要としません。

:::info[SMS (Twilio) を同梱していたリリースからのアップグレード]
`config.yaml` が移行前のものであるエージェントでは、何もする必要はありません。すでに SMS (Twilio) を使用していたエージェント（`.env` に `TWILIO_ACCOUNT_SID`、`TWILIO_AUTH_TOKEN`、`TWILIO_PHONE_NUMBER` がある、または `config.yaml` で `platforms.sms` が有効）には、`hermes update` の実行時、またはエージェントの初回実行時（CLI またはゲートウェイの起動時。`security.allow_lazy_installs` の設定に従います）に、カタログからプラグインが自動的にインストールされます。失敗した場合は間隔を空けて再試行され、`hermes update` は常に再試行します。これはエージェントごとに 1 回だけ行われます。後でプラグインを削除した場合（`hermes plugins remove sms`）、削除されたままになります。

アップグレード後に SMS (Twilio) をセットアップしたエージェントには、何もインストールされません。Hermes Labs のコードはユーザーが求めたときにのみインストールされるため、エージェントとゲートウェイは `hermes plugins install sms` を案内する 1 行を表示します。ダッシュボードとデスクトップ版の Channels ページでは、追加できるプラットフォームの一覧に Hermes Labs のプラットフォームは表示されません。ただし、プラグインを有効にして読み込むと SMS (Twilio) がそこに表示され、ほかのチャンネルと同じように設定できます。

「移行前のもの」とは、エージェントの `config.yaml` のスキーマ番号（`_config_version`）が 66 未満であるか、66 に達した時点で SMS (Twilio) の使用が記録されていたことを意味します。SMS (Twilio) の設定が `.env` にしかなく、`config.yaml` に番号がないエージェントは、新規セットアップとみなされます。アップグレード前にゲートウェイが SMS (Twilio) を動かしていたことがゲートウェイ自身の記録からわかる場合は、プラグインがインストールされます。記録がない場合は代わりにコマンドが案内されるので、`hermes plugins install sms` を実行してください。

例外が 1 つあります。`plugins.isolation: host` を設定しているエージェントは、カタログのプラグインをプラグインホストで読み込みますが、そこではプラットフォームアダプターを実行できません。プラグインはインストールされますが、そのエージェントがプラグインをプロセス内で読み込むようになるまで SMS (Twilio) は無効のままです。変更すべき設定はアップグレード時の通知に示されます。
:::

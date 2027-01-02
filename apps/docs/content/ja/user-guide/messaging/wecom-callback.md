---
sidebar_position: 15
title: "WeCom コールバック（自社開発アプリ）"
description: "WeCom のコールバックモードは Hermes コアから Hermes Labs プラグイン wecom に移行しました"
---

# WeCom コールバック（自社開発アプリ）

:::warning[Hermes Labs プラグイン]
WeCom は現在 Hermes Labs プラグインです。Nous Research が開発していますが、サポート対象外で、今後メンテナンスされない可能性が高いものです。コミュニティからの修正は歓迎します。
:::

WeCom（Enterprise WeChat）の自社開発アプリ向けコールバックプラットフォーム（`wecom_callback`）は、Hermes コアに含まれなくなりました。[NousResearch/hermes-labs-plugins](https://github.com/NousResearch/hermes-labs-plugins/tree/main/wecom) の Hermes Labs プラグイン `wecom` に、[WeCom AI Bot](wecom.md) モードとともに含まれています。完全なセットアップガイドはプラグイン側にあります。

## インストール

```bash
hermes plugins install wecom
```

プラグインを有効にするか尋ねられたら yes と答えてください（または `--enable` を付けます）。プラグインはエージェントごとにインストールされます。別のエージェントには `hermes -p <profile> plugins install wecom` を使用してください。その後ゲートウェイを再起動すると、このプラットフォームが利用できるようになります。

名前はすべて以前と同じです。`WECOM_CALLBACK_*` 環境変数（`WECOM_CALLBACK_CORP_ID`、`WECOM_CALLBACK_CORP_SECRET`、`WECOM_CALLBACK_AGENT_ID`、`WECOM_CALLBACK_TOKEN`、`WECOM_CALLBACK_ENCODING_AES_KEY`、`WECOM_CALLBACK_HOST`、`WECOM_CALLBACK_PORT`、`WECOM_CALLBACK_ALLOWED_USERS` など）、`config.yaml` の `platforms.wecom_callback` ブロック（`extra.corp_id`、複数企業のルーティング用の `extra.apps`、`extra.port` など）、`hermes-wecom-callback` ツールセット名は変わりません。コールバックリスナーのデフォルトポートも引き続き 8645 です。

:::info[WeCom を同梱していたリリースからのアップグレード]
`config.yaml` が移行前のものであるエージェントでは、何もする必要はありません。すでに WeCom のコールバックモードを使用していたエージェント（`.env` に `WECOM_CALLBACK_CORP_ID` と `WECOM_CALLBACK_CORP_SECRET` がある、または `config.yaml` に `platforms.wecom_callback.extra.corp_id` / `extra.apps` がある）には、`hermes update` の実行時、またはエージェントの初回実行時（CLI またはゲートウェイの起動時。`security.allow_lazy_installs` の設定に従います）に、カタログからプラグインが自動的にインストールされます。両方のモードを使用しているエージェントにも、プラグインは 1 回だけインストールされます。失敗した場合は間隔を空けて再試行され、`hermes update` は常に再試行します。後でプラグインを削除した場合（`hermes plugins remove wecom`）、削除されたままになります。

アップグレード後に WeCom をセットアップしたエージェント（認証情報を設定した場合も、`enabled: true` だけの場合も）には、何もインストールされません。Hermes Labs のコードはユーザーが求めたときにのみインストールされるため、エージェントとゲートウェイは `hermes plugins install wecom` を案内する 1 行を表示します。これを実行し、プラグインを有効にするか尋ねられたら yes と答えてください（デフォルトは no です。後から `hermes plugins enable wecom` で有効にできます）。ダッシュボードとデスクトップ版の Channels ページでは、追加できるプラットフォームの一覧に Hermes Labs のプラットフォームは表示されません。ただし、プラグインを有効にして読み込むと WeCom がそこに表示され、ほかのチャンネルと同じように設定できます。

「移行前のもの」とは、エージェントの `config.yaml` のスキーマ番号（`_config_version`）が 55 未満であるか、55 に達した時点で WeCom の使用が記録されていたことを意味します。WeCom の設定が `.env` にしかなく、`config.yaml` に番号がないエージェントは、新規セットアップとみなされます。アップグレード前にゲートウェイが WeCom を動かしていたことがゲートウェイ自身の記録からわかる場合は、プラグインがインストールされます。記録がない場合は代わりにコマンドが案内されるので、`hermes plugins install wecom` を実行してください。

例外が 1 つあります。`plugins.isolation: host` を設定しているエージェントは、カタログのプラグインをプラグインホストで読み込みますが、そこではプラットフォームアダプターを実行できません。プラグインはインストールされますが、そのエージェントがプラグインをプロセス内で読み込むようになるまで WeCom は無効のままです。変更すべき設定はアップグレード時の通知に示されます。
:::

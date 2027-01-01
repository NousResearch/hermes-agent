---
sidebar_position: 15
title: "Weixin (WeChat)"
description: "Weixin（個人向け WeChat）は Hermes コアから、デフォルトでインストールされる公式プラグイン weixin に移行しました"
---

# Weixin (WeChat)

Hermes は、Tencent の **iLink Bot API** を通じて [WeChat](https://weixin.qq.com/)（微信）の個人アカウントに接続します。これは WeCom（Enterprise WeChat）ではありません。WeCom については [WeCom アダプター](./wecom.md)を参照してください。

Weixin ゲートウェイプラットフォームは、Hermes コアに含まれなくなりました。Nous Research がメンテナンスする [NousResearch/hermes-official-plugins](https://github.com/NousResearch/hermes-official-plugins/tree/main/weixin) の公式プラグイン `weixin` として提供されます。アクセスポリシー、メディア、コンテキストトークン、トラブルシューティングを含む完全なガイドは、プラグインのリポジトリにあります。

## インストール

何もする必要はありません。`weixin` プラグインはすべての Hermes ホームに自動的にインストールされます。再インストールする場合（`hermes plugins remove weixin` の後など）は、次を実行します。

```bash
hermes plugins install weixin
```

プラグインはエージェントごとにインストールされます。別のエージェントには `hermes -p <profile> plugins install weixin` を使用してください。その後ゲートウェイを再起動すると、このプラットフォームが利用できるようになります。

## セットアップ

セットアップ方法は変わりません。`hermes gateway setup` を実行し、**Weixin** を選択して、WeChat で QR コードをスキャンしてログインします。ウィザードが iLink の認証情報を `.env` に保存します。

名前はすべて以前と同じです。`WEIXIN_*` 環境変数（`WEIXIN_ACCOUNT_ID`、`WEIXIN_TOKEN`、`WEIXIN_BASE_URL`、`WEIXIN_DM_POLICY`、`WEIXIN_HOME_CHANNEL` など）、`config.yaml` の `platforms.weixin` ブロック、Hermes ホームの `weixin/accounts/` に保存されたアカウント、`hermes-weixin` ツールセットは変わりません。

:::info[Weixin を同梱していたリリースからのアップグレード]
何もする必要はありません。`hermes update` の実行時、または各エージェントの初回起動時に、カタログからプラグインがインストールされます。既存の認証情報、アクセスポリシー、ホームチャンネルはそのまま機能します。
:::

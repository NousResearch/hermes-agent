import type { Translations } from './types'

type ThreadCopy = Translations['assistant']['thread']

// The error card's per-code title and body (lib/error-surface-copy.ts), keyed by error_surface.code.
export const jaErrorCodes: Partial<ThreadCopy['errorCodes']> = {
  compression_deferred: {
    title: '先にこのチャットの要約が必要です',
    body: '長いチャットは、短くまとめてから回答します。内容は失われていません。少し待ってからもう一度送信してください。',
    bodyNoRetry: 'すでに実行されたツールがある可能性があります。結果を確認してから続けてください。'
  },
  cron_session_read_only: {
    title: 'このチャットはスケジュールされたジョブ用です',
    body: 'このチャットはそのジョブの実行専用のため、メッセージは実行されませんでした。送信するには新しいチャットを開始してください。'
  },
  session_read_only: {
    title: 'このチャットは読み取り専用です',
    body: 'Hermes が表示はできても続行できない保存済みの履歴のため、メッセージは実行されませんでした。送信するには新しいチャットを開始してください。'
  },
  workspace_unavailable: {
    title: 'このチャットのフォルダーが見つかりません',
    body: 'このチャットの作業フォルダーが移動または削除されたため、メッセージは実行されませんでした。フォルダーを作り直すか、「Move to project」で別のフォルダーを割り当ててから、もう一度お試しください。'
  },
  auth: {
    title: provider => `${provider} が API キーを拒否しました`,
    body: () => '保存されたキーが無効か、取り消されています。キーを更新してから、メッセージを再送してください。'
  },
  auth_permanent: {
    title: provider => `${provider} が API キーを拒否しました`,
    body: () => '保存されたキーが無効か、取り消されています。キーを更新してから、メッセージを再送してください。'
  },
  billing: {
    title: provider => `${provider} のクレジットが不足しています`,
    body: provider => `${provider} で有料モデルを使い続けるには、クレジットを追加してください。`
  },
  no_reply: {
    title: '返信が届きませんでした',
    body: 'Hermes はこのターンを完了しましたが、返信がこのウィンドウに届きませんでした。再試行してもう一度送信してください。'
  },
  upstream_blocked: {
    title: provider => `${provider} がこのリクエストをブロックしました`,
    body: provider =>
      `${provider} の手前にあるファイアウォールが、モデルに届く前にリクエストを拒否しました。プロバイダーを切り替えるか、カスタムの User-Agent を設定してください。`
  },
  context_overflow: {
    title: 'このチャットは長すぎます',
    body: (_provider, model) =>
      `会話が${model ? ` ${model} の` : 'モデルの'}コンテキストウィンドウに収まらなくなりました。続けるには会話を圧縮してください。`
  },
  payload_too_large: {
    title: 'このメッセージは大きすぎます',
    body: provider =>
      `添付ファイルを含むリクエストが ${provider} のサイズ上限を超えています。会話を圧縮するか、添付ファイルを削除してください。`
  },
  model_not_found: {
    title: (_provider, model) => `${model || 'このモデル'} は利用できません`,
    body: (provider, model) =>
      `${provider} はお使いのアカウントで ${model || 'このモデル'} を提供していません。別のモデルを選んでください。`
  },
  truncated: {
    title: '返信が途中で切れました',
    body: (_provider, model) =>
      `${model || 'モデル'} の返答が完了前に止まりました。「続行」で中断したところから再開できます。`
  },
  loop_error: {
    title: 'Hermes はこのステップを完了できませんでした',
    body: '返信の処理中に問題が発生しました。再試行してください。再び発生する場合は、詳細から診断情報を送信してください。'
  },
  agent_init_failed: {
    title: 'このチャットを開始できませんでした',
    body: provider =>
      `Hermes はこのチャットで ${provider} に接続できませんでした。再試行してください。失敗が続く場合は、設定でプロバイダーを確認してください。`
  },
  SESSION_NOT_OWNED: {
    title: 'チャットが別の場所で開かれています',
    body: 'このチャットは別の Hermes ウィンドウまたはターミナルで開かれています。ここで新しいチャットを開始するか、先にそちらで閉じてください。'
  },
  disk_full: {
    title: 'ディスクがいっぱいです',
    body: 'Hermes はこの会話を保存できませんでした。空き容量を確保してから再試行してください。'
  },
  free_tier_disabled: {
    title: 'サインインしてチャットを続ける',
    body: 'Nous アカウントでサインインすると、チャットを続けられます。無料です。'
  },
  free_tier_rate_limited: {
    title: '無料枠を使い切りました',
    body: '続けるには Nous Portal にサインインまたは登録するか、別のプロバイダーを接続してください。'
  },
  free_tier_at_capacity: {
    title: '無料枠が混み合っています',
    body: 'サインインすると待たずに使えます（無料）。または、しばらくしてからもう一度お試しください。'
  },
  free_tier_model_not_free: {
    title: 'このモデルにはサインインが必要です',
    body: '現在は無料モデルを使用しています。Nous アカウントでサインインすると、より多くのモデルを無料で使えます。'
  },
  free_tier_route: {
    title: '無料モデルに接続できません',
    body: 'Nous アカウントで無料でサインインするか、NOUS_INFERENCE_BASE_URL の設定を確認してください。'
  },
  free_tier_outage: {
    title: '無料モデルで問題が発生しています',
    body: '1 分ほどしてからメッセージを再送してください。'
  },
  free_tier_refused: {
    title: 'サインインしてチャットを続ける',
    body: 'Nous アカウントでのサインインは無料です。'
  },
  launch_credentials_unavailable: {
    title: 'このチャットの API キーが変更されました',
    body: 'このチャットの開始時の API キーがその後変更または削除されたため、メッセージは送信されませんでした。開いているチャットが自動で別のキーに切り替わることはありません。「新しいセッションを開始」で現在のキーを使ってください。'
  },
  local_model_not_found: {
    title: (_provider, model) => `${model || 'このローカルモデル'} がこのコンピューターに見つかりません`,
    body: '削除されたか、名前が間違っている可能性があります。メッセージはどのモデルにも送信されていません。別のモデルを選んでください。'
  },
  local_pick_pending: {
    title: 'ローカルモデルへの切り替えが完了していません',
    body: 'メッセージはどのモデルにも送信されていません。再試行して切り替えを完了し、求められたら確認するか、別のモデルを選んでください。'
  },
  local_runtime_unavailable: {
    title: 'ローカルモデルサーバーに接続できません',
    body: 'ローカルモデルサーバーはまだ動作していません。起動中の可能性があります。少し待ってから再試行するか、別のモデルに切り替えてください。',
    bodyNoRetry:
      'Hermes デスクトップアプリで「ランタイムをインストール」を選択してください。インストール済みの場合は「オンにする」を選択します。ターミナルで `hermes model` を実行するか、別のモデルに切り替えることもできます。'
  },
  data_policy_denied: {
    title: 'このチャットには、あなたのデータで学習しないモデルが必要です',
    body: (provider, model) =>
      `このチャットには接続済みアプリの結果が含まれています。${provider} の ${model || 'このモデル'} はあなたのデータで学習する可能性があるため、Hermes は送信しませんでした。学習しないモデルを選ぶか、新しいチャットを開始してください。`
  }
}

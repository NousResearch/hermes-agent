import type { ApprovalCopy } from './types_approval'

export const jaApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: 'Hermes ゲートウェイが接続されていません',
  sendFailed: '承認応答を送信できませんでした',
  run: '実行',
  command: 'コマンド',
  moreOptions: 'その他の承認オプション',
  allowSession: 'このセッションで許可',
  alwaysAllowMenu: '常に許可…',
  jumpToApproval: '承認が必要',
  reject: '拒否',
  alwaysTitle: 'このコマンドを常に許可しますか？',
  alwaysDescription: pattern =>
    `これにより "${pattern}" パターンが永続的な許可リスト (~/.hermes/config.yaml) に追加されます。Hermes はこのセッションや将来のセッションで、このようなコマンドについて再度尋ねません。`,
  alwaysAllow: '常に許可',
  deny: '拒否',
  allow: '許可',
  allowHint: 'サンドボックスをオフにするまで',
  denyReason: '拒否の理由',
  denyReasonPlaceholder: 'Hermes に理由を伝える（任意）',
  access: {
    title: 'フォルダーアクセス',
    readOnly: '読み取り専用',
    readWrite: '読み取り/書き込み',
    timedOut: folder =>
      `リクエストがタイムアウトしました — フォルダー ${folder} へのアクセスは許可されませんでした。Hermes にもう一度試すよう依頼してください。`,
    alwaysTitle: 'このフォルダーを常に許可しますか？',
    alwaysDescription:
      'フォルダーがこのプロファイルのサンドボックスに追加されます。Hermes はどのチャットでも再度尋ねません。'
  },
  network: {
    title: 'サイトへのアクセス',
    timedOut: site =>
      `リクエストがタイムアウトしました — ${site} へのアクセスは許可されませんでした。Hermes にもう一度試すよう依頼してください。`,
    alwaysTitle: 'このサイトを常に許可しますか？',
    alwaysDescription:
      'サイトがこのプロファイルの許可済みサイトに追加されます。Hermes はどのチャットでも再度尋ねません。'
  },
  spoken: {
    asksCommand: who => `${who} がコマンドの実行を求めています`,
    asksAccess: who => `${who} がフォルダーへのアクセスを求めています`,
    asksNetwork: who => `${who} がウェブサイトへのアクセスを求めています`,
    position: (index, total) => `${total} 件中 ${index} 件目`,
    needed: card => `承認が必要です: ${card}`,
    runLasts: run => `${run} は今回だけ許可します。`,
    allowLasts: (allow, until) => `${allow}: ${until}。`,
    approvedOnce: target => `今回のみ承認: ${target}`,
    allowed: target => `許可しました: ${target}`,
    allowedSession: target => `このセッションで許可: ${target}`,
    alwaysAllowed: target => `常に許可: ${target}`,
    rejected: target => `拒否しました: ${target}`,
    denied: target => `拒否しました: ${target}`
  },
  device: {
    badge: 'あなたのコンピューター',
    badgeHint: 'エージェントのマシンではなく、あなたのコンピューターで実行されました。'
  }
}

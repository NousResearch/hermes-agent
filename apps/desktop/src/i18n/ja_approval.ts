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
  device: {
    badge: 'あなたのコンピューター',
    badgeHint: 'エージェントのマシンではなく、あなたのコンピューターで実行されました。',
    askTitle: (agent, machine) => `${machine} の ${agent} にこのコンピューターの使用を許可しますか？`,
    askBody:
      'このエージェントは、通常のコマンド承認を経て、ここでコマンドの実行、ファイルの編集、アプリの操作ができます。「許可しない」を選ぶとこのエージェントではオフになります。エージェントのページから再びオンにできます。',
    allow: '許可',
    deny: '許可しない',
    askFailed: '回答を保存できませんでした'
  },
  runsOn: {
    device: 'あなたのコンピューターで実行',
    deviceHint: 'このアプリ経由で、エージェントのマシンやサンドボックスの外で実行されます。このコンピューターで行ってよい操作だけを許可してください。',
    ssh: 'エージェントのSSHホストで実行',
    docker: 'エージェントのDockerコンテナで実行',
    sandbox: 'エージェントのクラウドサンドボックスで実行',
    other: name => `エージェントの${name}環境で実行`,
    agentHint: 'マウントされたファイルに影響する場合があります。'
  },
  boundary: {
    hostLabel: '実行場所',
    toolHost: 'エージェントのツールホスト',
    device: 'このコンピューター',
    availabilityLabel: '利用可否',
    availability: { verified: '今確認済み', configured: '設定済み（未確認）', unavailable: '利用不可', unknown: '不明' },
    unavailableNotice: '現在利用できません。このコマンドは実行されず、Hermes が別の場所で代わりに実行することもありません。',
    filesLabel: 'ファイル',
    files: { host: 'そのマシン全体', device: 'このコンピューター全体', unknown: '報告なし' },
    filesNone: 'マウントされたフォルダーなし',
    filesMore: count => `ほか ${count} 件`,
    filesMoreReadOnly: count => `ほか読み取り専用 ${count} 件（自動）`,
    hostAccess: 'ホストアクセス有効',
    networkLabel: 'ネットワーク',
    network: { unrestricted: 'サンドボックス制限なし', on: 'オン', off: 'オフ', unknown: '報告なし' },
    source: { verified: '確認済み', configured: '設定値', unknown: '不明' }
  }
}

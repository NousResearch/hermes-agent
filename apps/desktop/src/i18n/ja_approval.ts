import type { ApprovalCopy } from './types_approval'

export const jaApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: 'Hermes ゲートウェイが接続されていません',
  sendFailed: '承認応答を送信できませんでした',
  alreadyAnswered: 'このリクエストは回答済みです。今回の選択は確認できませんでした。',
  permanentUnconfirmed: 'このリクエストは回答済みです。常に許可されたかどうかは確認できませんでした。',
  timedOutSystemLine:
    '承認がタイムアウトしました — コマンドは実行されませんでした。Hermes にもう一度依頼するか、設定 → 安全 → 承認タイムアウトで上限を引き上げてください。',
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
    badgeHint: 'エージェントのマシンではなく、あなたのコンピューターで実行されました。',
    askTitle: (agent, machine) => `${machine} の ${agent} にこのコンピューターの使用を許可しますか？`,
    askBody:
      'このエージェントは、通常のコマンド承認を経て、ここでコマンドの実行、ファイルの編集、アプリの操作ができます。「許可しない」を選ぶとこのエージェントではオフになります。エージェントのページから再びオンにできます。',
    askBodyUnsaved:
      'このエージェントは、通常のコマンド承認を経て、ここでコマンドの実行、ファイルの編集、アプリの操作ができます。回答は保存されません。「許可」はこのチャットの間、「許可しない」は今回のリクエストにのみ適用されます。',
    allow: '許可',
    deny: '許可しない',
    askFailed: '回答を保存できませんでした'
  },
  fileEdit: {
    title: 'このファイル変更を許可しますか？',
    partial: 'この変更は長すぎるため全体を表示できません。中間部分は省略されています。'
  },
  spend: {
    title: 'この有料動画を開始しますか？',
    timedOutSystemLine:
      '承認がタイムアウトしました — 動画は開始されず、料金も発生していません。まだ必要なら Hermes にもう一度依頼してください。'
  },
  schedule: {
    title: 'このジョブをスケジュールしますか？',
    allowSession: 'このチャットで許可',
    alwaysAllowMenu: '新しいジョブを常に許可…',
    alwaysTitle: '新しいスケジュールジョブを常に許可しますか？',
    alwaysDescription:
      'Hermes は確認せずにスケジュールジョブを作成します。config.yaml の command_allowlist から cron_create を削除すると、確認が再び有効になります。',
    timedOutSystemLine:
      '承認がタイムアウトしました — ジョブは作成されませんでした。Hermes にもう一度依頼するか、設定 → 安全 → 承認タイムアウトで上限を引き上げてください。',
    editTitle: 'このジョブを変更しますか？',
    editTimedOutSystemLine:
      '承認がタイムアウトしました — ジョブは変更されませんでした。Hermes にもう一度依頼するか、設定 → 安全 → 承認タイムアウトで上限を引き上げてください。',
    batchTitle: 'これらのジョブをスケジュールしますか？',
    batchSelected: (kept: number, total: number) => `${total} 件中 ${kept} 件を選択`,
    batchNone: '許可するジョブを 1 つ以上選択してください',
    savedJob: (name: string) => `「${name}」を保存しました`,
    undo: '元に戻す',
    undone: '削除しました',
    undoFailed: '削除できませんでした'
  },
  requestedBy: name => `依頼元のサブエージェント: ${name}`,
  requestedByMore: (name, more) => `${name} (+${more} 件)`,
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
    hostAccess: 'ホストアクセス有効',
    networkLabel: 'ネットワーク',
    network: { unrestricted: 'サンドボックス制限なし', on: 'オン', off: 'オフ', unknown: '報告なし' },
    source: { verified: '確認済み', configured: '設定値', unknown: '不明' }
  }
}

export const jaUpdateWait = {
  preflightHeading: (count: number) => `${count} 件のアクティブなタスクが実行中です`,
  preflightBody:
    '実行中の作業が自動で中断されることはありません。今すぐ更新を開始すると、完了を待ってから再起動します。',
  windowsAppBody:
    'この作業が終わるまで最長 10 分間 Hermes は閉じ、その後更新して再び開きます。それでも実行中のものは停止されます。',
  preflightErrorHeading: 'アクティブなタスクを確認できませんでした',
  retryCheck: '再確認',
  updateWhenIdle: '完了後に更新',
  waitingTitle: '実行中の作業が完了するのを待っています',
  waitingBody: '実行中の作業は中断されません。すべて完了すると更新が自動的に続行されます。',
  waitingCountdown: (remaining: string) => `待機ウィンドウ: 残り ${remaining}`,
  waitingForAnswer: 'あなたの回答待ち',
  openChat: 'チャットを開く',
  continueInBackground: 'バックグラウンドで続行',
  cancelUpdate: '更新をキャンセル',
  cancelling: 'キャンセル中…',
  cancelUnavailable: '更新の適用がすでに始まっているため、キャンセルできません。',
  forceAction: '作業を停止して今すぐ更新',
  forceConfirmTitle: '実行中の作業を停止して今すぐ更新しますか？',
  forceConfirmBody: (count: number) =>
    `${count} 件の実行中タスクを中断し、バックエンドをすぐに再起動します。`,
  forceConfirmAction: '停止して今すぐ更新',
  forcing: '実行中の作業を停止しています…',
  keepWaiting: '待機を続ける',
  pillHint: (count: number) => (count > 0 ? `待機中 · ${count}` : '待機中'),
  pillTooltip: (count: number) => `バックエンド更新は ${count} 件の作業完了を待機中 — クリックして表示`,
  kindChat: '実行中のチャット',
  kindRoutine: '実行中のルーチン',
  kindSubagent: 'サブエージェント',
  kindProcess: 'バックグラウンドコマンド',
  kindWork: 'アクティブなタスク'
}

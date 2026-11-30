import type { CronControlCopy } from './types_cron_control'

export const jaCronControl: CronControlCopy = {
  stop: '停止',
  stopping: '停止中…',
  stopped: '実行をキャンセルしました',
  finishedFirst: '停止する前に実行が終了しました',
  nothingToStop: '実行中のジョブはありません',
  failedStop: '実行を停止できませんでした',
  lastCancelled: (reason: string) => (reason ? `前回の実行はキャンセルされました: ${reason}` : '前回の実行はキャンセルされました'),
  catchUpLabel: '見逃した実行',
  catchUpHint: 'Hermes が動いていない間に見逃した実行の扱い。',
  allowVaultUnlock: 'このジョブに保管庫のロック解除をリクエストすることを許可',
  allowVaultUnlockHint: 'ジョブで Bitwarden または 1Password が必要な場合は、実行履歴から続行できます。',
  continueVaultUnlock: '続行',
  vaultUnlockWaiting: backend => `${backend} のロック解除を待機中`,
  catchUpChoices: {
    default: '既定の設定に従う',
    run: '復帰時に1回だけ実行',
    skip: 'スキップする'
  }
}

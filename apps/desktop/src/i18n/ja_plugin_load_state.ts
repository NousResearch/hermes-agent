import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const jaPluginLoadState: PluginLoadStateTranslations = {
  loadStale: '古いコードを実行中',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `このエージェントが読み込んだ後に、${name} のファイルがディスク上で変更されました。実行中: ${running}、ディスク上: ${onDisk}。`,
  loadFailedBadge: '読み込みに失敗',
  loadFailedTip: (name: string, error: string) =>
    `${name} を読み込めませんでした: ${error}`,
  reloadFromDisk: 'ディスクから再読み込み',
  reloadFromDiskTip: '再インストールせずに、現在ディスク上にある状態のプラグインを読み込みます。MCP サーバーとスキルはすぐに、Python ツールは新しいチャットで更新されます。',
  reloaded: (name: string) =>
    `${name} を再読み込みしました。このエージェントはディスク上のファイルを実行しています。`,
  reloadStillStale: (name: string) =>
    `再読み込み後も ${name} は古いコードを実行しています。`,
  reloadFailed: (name: string) =>
    `${name} を再読み込みできませんでした`,
  reloadUnverified: (name: string) =>
    `再読み込み後、${name} は実行されていません。理由は行を確認してください。`,
  reloadRestartRequired: (name: string) =>
    `${name} はここで再読み込みされました。新しいコードをすべての場所で有効にするには Hermes を再起動してください。`
}

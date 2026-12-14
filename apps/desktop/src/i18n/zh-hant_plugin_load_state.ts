import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const zhHantPluginLoadState: PluginLoadStateTranslations = {
  loadStale: '正在執行舊程式碼',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `此代理程式載入 ${name} 後，其磁碟上的檔案已變更。執行中：${running}；磁碟上：${onDisk}。`,
  loadFailedBadge: '載入失敗',
  loadFailedTip: (name: string, error: string) =>
    `${name} 未能載入：${error}`,
  reloadFromDisk: '從磁碟重新載入',
  reloadFromDiskTip: '依磁碟上目前的內容載入外掛，無需重新安裝。MCP 伺服器與技能會立即更新，Python 工具則在新對話中更新。',
  reloaded: (name: string) =>
    `已重新載入 ${name}：此代理程式現在執行磁碟上的檔案。`,
  reloadStillStale: (name: string) =>
    `重新載入後，${name} 仍在執行舊程式碼。`,
  reloadFailed: (name: string) =>
    `無法重新載入 ${name}`,
  reloadUnverified: (name: string) =>
    `重新載入後 ${name} 未在執行；請查看其所在列了解原因。`,
  reloadRestartRequired: (name: string) =>
    `${name} 已在此處重新載入。請重新啟動 Hermes，使新程式碼在所有地方生效。`
}

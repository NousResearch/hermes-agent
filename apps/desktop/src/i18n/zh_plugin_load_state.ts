import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const zhPluginLoadState: PluginLoadStateTranslations = {
  loadStale: '正在运行旧代码',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `此智能体加载 ${name} 后，其磁盘上的文件已更改。正在运行：${running}；磁盘上：${onDisk}。`,
  loadFailedBadge: '加载失败',
  loadFailedTip: (name: string, error: string) =>
    `${name} 未能加载：${error}`,
  reloadFromDisk: '从磁盘重新加载',
  reloadFromDiskTip: '按磁盘上的当前内容加载插件，无需重新安装。MCP 服务器和技能立即更新，Python 工具在新对话中更新。',
  reloaded: (name: string) =>
    `已重新加载 ${name}：此智能体现在运行磁盘上的文件。`,
  reloadStillStale: (name: string) =>
    `重新加载后，${name} 仍在运行旧代码。`,
  reloadFailed: (name: string) =>
    `无法重新加载 ${name}`,
  reloadUnverified: (name: string) =>
    `重新加载后 ${name} 未在运行；请查看其所在行了解原因。`,
  reloadRestartRequired: (name: string) =>
    `${name} 已在此处重新加载。请重启 Hermes，使新代码在所有地方生效。`
}

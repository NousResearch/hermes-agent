import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const ruPluginLoadState: PluginLoadStateTranslations = {
  loadStale: 'Работает старый код',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `Файлы ${name} изменились на диске после того, как этот агент его загрузил. Работает: ${running}; на диске: ${onDisk}.`,
  loadFailedBadge: 'Не удалось загрузить',
  loadFailedTip: (name: string, error: string) =>
    `${name} не загрузился: ${error}`,
  reloadFromDisk: 'Перезагрузить с диска',
  reloadFromDiskTip: 'Загружает плагин в том виде, в каком он сейчас лежит на диске, без переустановки. MCP-серверы и навыки обновляются сразу, инструменты Python — в новых чатах.',
  reloaded: (name: string) =>
    `${name} перезагружен: агент теперь выполняет файлы с диска.`,
  reloadStillStale: (name: string) =>
    `${name} после перезагрузки по-прежнему выполняет старый код.`,
  reloadFailed: (name: string) =>
    `Не удалось перезагрузить ${name}`,
  reloadUnverified: (name: string) =>
    `${name} не запущен после перезагрузки; причина указана в его строке.`,
  reloadRestartRequired: (name: string) =>
    `${name} перезагружен здесь. Перезапустите Hermes, чтобы новый код заработал везде.`
}

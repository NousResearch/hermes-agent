import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const esPluginLoadState: PluginLoadStateTranslations = {
  loadStale: 'Ejecuta código anterior',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `Los archivos de ${name} cambiaron en el disco después de que este agente lo cargara. En ejecución: ${running}; en el disco: ${onDisk}.`,
  loadFailedBadge: 'No se pudo cargar',
  loadFailedTip: (name: string, error: string) =>
    `${name} no se cargó: ${error}`,
  reloadFromDisk: 'Recargar desde el disco',
  reloadFromDiskTip: 'Carga el plugin tal como está ahora en el disco, sin reinstalarlo. Los servidores MCP y las habilidades se actualizan al momento; las herramientas de Python, en los chats nuevos.',
  reloaded: (name: string) =>
    `${name} recargado: este agente ya ejecuta los archivos del disco.`,
  reloadStillStale: (name: string) =>
    `${name} sigue ejecutando código anterior después de recargarlo.`,
  reloadFailed: (name: string) =>
    `No se pudo recargar ${name}`
}

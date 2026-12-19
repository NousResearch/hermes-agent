import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const frPluginLoadState: PluginLoadStateTranslations = {
  loadStale: 'Exécute un code plus ancien',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `Les fichiers de ${name} ont changé sur le disque après le chargement par cet agent. En cours : ${running} ; sur le disque : ${onDisk}.`,
  loadFailedBadge: 'Échec du chargement',
  loadFailedTip: (name: string, error: string) =>
    `${name} ne s’est pas chargé : ${error}`,
  reloadFromDisk: 'Recharger depuis le disque',
  reloadFromDiskTip: 'Charge le plugin tel qu’il est maintenant sur le disque, sans le réinstaller. Les serveurs MCP et les compétences sont mis à jour aussitôt ; les outils Python dans les nouvelles discussions.',
  reloaded: (name: string) =>
    `${name} rechargé : cet agent exécute désormais les fichiers du disque.`,
  reloadStillStale: (name: string) =>
    `${name} exécute toujours un code plus ancien après le rechargement.`,
  reloadFailed: (name: string) =>
    `Impossible de recharger ${name}`,
  reloadUnverified: (name: string) =>
    `${name} ne s'exécute pas après le rechargement ; sa ligne en indique la raison.`,
  reloadRestartRequired: (name: string) =>
    `${name} a été rechargé ici. Redémarrez Hermes pour que le nouveau code prenne effet partout.`
}

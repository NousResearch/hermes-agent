import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const dePluginLoadState: PluginLoadStateTranslations = {
  loadStale: 'Führt älteren Code aus',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `Die Dateien von ${name} haben sich auf dem Datenträger geändert, nachdem dieser Agent es geladen hat. Läuft: ${running}; auf dem Datenträger: ${onDisk}.`,
  loadFailedBadge: 'Laden fehlgeschlagen',
  loadFailedTip: (name: string, error: string) =>
    `${name} wurde nicht geladen: ${error}`,
  reloadFromDisk: 'Vom Datenträger neu laden',
  reloadFromDiskTip: 'Lädt das Plugin so, wie es jetzt auf dem Datenträger liegt, ohne Neuinstallation. MCP-Server und Skills werden sofort aktualisiert, Python-Tools in neuen Chats.',
  reloaded: (name: string) =>
    `${name} neu geladen: Dieser Agent führt jetzt die Dateien vom Datenträger aus.`,
  reloadStillStale: (name: string) =>
    `${name} führt nach dem Neuladen weiterhin älteren Code aus.`,
  reloadFailed: (name: string) =>
    `${name} konnte nicht neu geladen werden`,
  reloadUnverified: (name: string) =>
    `${name} läuft nach dem Neuladen nicht; den Grund zeigt seine Zeile.`,
  reloadRestartRequired: (name: string) =>
    `${name} wurde hier neu geladen. Starte Hermes neu, damit der neue Code überall wirksam wird.`
}

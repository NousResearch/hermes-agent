import type { PluginLoadStateTranslations } from './types_plugin_update'

/** Plugins tab: a plugin whose files changed after the agent loaded it, and Reload from disk. */
export const enPluginLoadState: PluginLoadStateTranslations = {
  loadStale: 'Running older code',
  loadStaleTip: (name: string, running: string, onDisk: string) =>
    `The files of ${name} changed on disk after this agent loaded it. Running ${running}; on disk ${onDisk}.`,
  loadFailedBadge: 'Failed to load',
  loadFailedTip: (name: string, error: string) =>
    `${name} did not load: ${error}`,
  reloadFromDisk: 'Reload from disk',
  reloadFromDiskTip: 'Load the plugin as it is on disk now, without reinstalling. MCP servers and skills update at once; Python tools in new chats.',
  reloaded: (name: string) =>
    `${name} reloaded: this agent now runs the files on disk.`,
  reloadStillStale: (name: string) =>
    `${name} still runs older code after the reload.`,
  reloadFailed: (name: string) =>
    `Couldn't reload ${name}`,
  reloadUnverified: (name: string) =>
    `${name} is not running after the reload; check its row for the reason.`,
  reloadRestartRequired: (name: string) =>
    `${name} reloaded here. Restart Hermes for the new code to take effect everywhere.`
}

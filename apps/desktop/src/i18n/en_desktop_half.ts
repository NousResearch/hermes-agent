import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

/** Plugins: an agent's package differs from the app's one copy of its desktop half. */
export const enDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) =>
    `${agent} has ${agentVersion} · the app is running ${appVersion}`,
  useDesktopHalfInApp: version => `Use ${version} in the app`,
  desktopHalfInApp: (name, version) => `The app is now running ${name} ${version}`,
  desktopHalfAdoptFailed: name => `Couldn't switch the app's copy of ${name}`,
  desktopHalfRefused: (name, reason) =>
    `The app kept its copy of ${name}: the package's new desktop half was refused (${reason})`
}

import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

/** Plugins: an agent's package differs from the app's one copy of its desktop half. */
export const zhHantDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) =>
    `${agent} 安裝的是 ${agentVersion} · 應用程式正在執行 ${appVersion}`,
  useDesktopHalfInApp: version => `在應用程式中使用 ${version}`,
  desktopHalfInApp: (name, version) => `應用程式現在執行 ${name} ${version}`,
  desktopHalfAdoptFailed: name => `無法切換應用程式中的 ${name}`,
  desktopHalfRefused: (name, reason) => `應用程式保留了 ${name} 的現有副本：該套件的新桌面部分被拒絕（${reason}）`
}

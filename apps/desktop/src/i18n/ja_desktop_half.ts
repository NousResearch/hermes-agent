import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

/** Plugins: an agent's package differs from the app's one copy of its desktop half. */
export const jaDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) =>
    `${agent} は ${agentVersion} · アプリは ${appVersion} を実行中`,
  useDesktopHalfInApp: version => `アプリで ${version} を使う`,
  desktopHalfInApp: (name, version) => `アプリは ${name} ${version} を実行しています`,
  desktopHalfAdoptFailed: name => `アプリの ${name} を切り替えられませんでした`
}

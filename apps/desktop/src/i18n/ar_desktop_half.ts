import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

/** Plugins: an agent's package differs from the app's one copy of its desktop half. */
export const arDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) =>
    `لدى ${agent} الإصدار ${agentVersion} · يعمل التطبيق بالإصدار ${appVersion}`,
  useDesktopHalfInApp: version => `استخدم ${version} في التطبيق`,
  desktopHalfInApp: (name, version) => `يعمل التطبيق الآن بـ ${name} ${version}`,
  desktopHalfAdoptFailed: name => `تعذر تبديل نسخة التطبيق من ${name}`,
  desktopHalfRefused: (name, reason) => `احتفظ التطبيق بنسخته من ${name}: رُفض جزء سطح المكتب الجديد للحزمة (${reason})`
}

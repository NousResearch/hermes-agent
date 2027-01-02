import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

/** Plugins: an agent's package differs from the app's one copy of its desktop half. */
export const esDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) => `${agent} tiene ${agentVersion} · la app usa ${appVersion}`,
  useDesktopHalfInApp: version => `Usar ${version} en la app`,
  desktopHalfInApp: (name, version) => `La app ahora usa ${name} ${version}`,
  desktopHalfAdoptFailed: name => `No se pudo cambiar la copia de ${name} de la app`,
  desktopHalfRefused: (name, reason) =>
    `La app conserva su copia de ${name}: se rechazó la nueva mitad de escritorio del paquete (${reason})`
}

import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

/** Plugin: il pacchetto di un agente è diverso dall’unica copia della parte desktop nell’app. */
export const itDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) =>
    `${agent} ha la ${agentVersion} · l’app usa la ${appVersion}`,
  useDesktopHalfInApp: version => `Usa la ${version} nell’app`,
  desktopHalfInApp: (name, version) => `Ora l’app usa ${name} ${version}`,
  desktopHalfAdoptFailed: name => `Impossibile cambiare la copia di ${name} nell’app`,
  desktopHalfRefused: (name, reason) =>
    `L’app ha mantenuto la sua copia di ${name}: la nuova parte desktop del pacchetto è stata rifiutata (${reason})`
}

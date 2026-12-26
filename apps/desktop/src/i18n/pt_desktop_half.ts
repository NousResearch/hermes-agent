import type { DesktopHalfMismatchTranslations } from './types_plugin_update'

export const ptDesktopHalf: DesktopHalfMismatchTranslations = {
  desktopHalfMismatch: (agent, agentVersion, appVersion) =>
    `${agent} está com ${agentVersion} · o app está rodando ${appVersion}`,
  useDesktopHalfInApp: version => `Usar ${version} no app`,
  desktopHalfInApp: (name, version) => `O app agora está rodando ${name} ${version}`,
  desktopHalfAdoptFailed: name => `Não foi possível trocar a cópia de ${name} do app`,
  desktopHalfRefused: (name, reason) =>
    `O app manteve a cópia de ${name}: a nova metade de desktop do pacote foi recusada (${reason})`
}

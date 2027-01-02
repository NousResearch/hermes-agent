import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const ptPluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Capacidades do host',
  pinInspectionFailed: (pin, reason) => `Não foi possível inspecionar o commit ${pin}: ${reason}`,
  pinInspectionMismatch: pin => `O commit ${pin} não foi inspecionado. Refaça a revisão antes de instalar.`,
  folderAccess: {
    title: 'Acesso a pastas',
    hint: (name: string) => `${name} pode ler e alterar arquivos nestas pastas. A revogação vale imediatamente.`,
    revoke: 'Revogar',
    revokeLabel: (path: string) => `Revogar acesso a ${path}`,
    revoked: (name: string, path: string) => `${name} não pode mais usar ${path}.`,
    revokeFailed: (name: string) => `Não foi possível revogar o acesso a pastas de ${name}`,
    pickerTitle: (name: string) => `Escolha uma pasta para ${name}`,
    pickerButton: 'Permitir acesso',
    refusedProtected: (name: string) =>
      `${name} não pode usar essa pasta: ela contém configurações, chaves ou dados de plugins do Hermes. Escolha uma pasta que não os contenha.`,
    loadFailed: (name: string) => `Não foi possível carregar as pastas compartilhadas com ${name}.`
  },
  updateToPin: (sha: string) => `Atualizar para ${sha}`,
  updateFailed: (name: string) => `Não foi possível atualizar ${name}`,
  updateDesktopHalfFailed: (name: string, reason: string) =>
    `${name} foi atualizado no Hermes, mas a página dele neste app não: ${reason}`,
  updated: (name: string) => `${name} atualizado para o pin atual do catálogo. Reinicie o gateway para aplicar.`,
  updateConsentTitle: (name: string) => `${name} pede mais`,
  updateConsentBody: (name: string, sha: string) =>
    `O novo pin do catálogo de ${name} (${sha}) adiciona superfícies que a versão instalada não tem. Aplique apenas se confiar nelas:`,
  updateConsentConfirm: 'Aplicar atualização',
  updateScanTitle: (name: string) => `A verificação de segurança sinalizou ${name}`,
  updateScanBody: (name: string, count: number) =>
    `A atualização de ${name} recebeu veredito de cautela (${count} ${count === 1 ? 'constatação' : 'constatações'}). Toda atualização é verificada. Aplique apenas se confiar na fonte:`,
  updateScanMore: (count: number) => `+ ${count} mais`,
  updateScanConfirm: 'Atualizar mesmo assim',
  updateScanBlocked: (name: string) =>
    `A verificação de segurança bloqueou a atualização de ${name} (veredito de perigo). Não é possível ignorar.`,
  updatedGit: (name: string) => `${name} atualizado para o commit mais recente.`,
  leftoverAccess: {
    title: 'Acesso salvo ainda está aí',
    message: (skill: string, things: string) =>
      `${skill} foi removida, mas acesso a pastas ou páginas continua salvo para: ${things}. Nenhum plugin instalado conhecido o usa.`,
    clear: 'Limpar acesso',
    cleared: 'Acesso salvo limpo.',
    clearFailed: 'Não foi possível limpar o acesso salvo',
    uncertain: 'Pode pertencer a outro plugin.'
  }
}

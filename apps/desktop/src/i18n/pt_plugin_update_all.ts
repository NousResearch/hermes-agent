import type { PluginUpdateAllTranslations } from './types_plugin_update'

/** Plugins tab: "Update all" and the auto-update switch. */
export const ptPluginUpdateAll: PluginUpdateAllTranslations = {
  updateAll: 'Atualizar tudo',
  updatingAll: 'Atualizando…',
  updateAllTip: 'Verifica todos os plugins instalados e aplica as atualizações que não precisam de revisão',
  updateAllDone: (updated: number, review: number, failed: number) =>
    `${updated} atualizados` + (review ? `, ${review} para revisar` : '') + (failed ? `, ${failed} falharam` : ''),
  updateAllNone: 'Todos os plugins estão atualizados',
  updateAllFailed: 'Não foi possível atualizar os plugins',
  checkForUpdates: 'Verificar atualizações',
  checkingForUpdates: 'Verificando…',
  updatesAvailable: (count: number) =>
    count === 1 ? '1 atualização de plugin disponível' : `${count} atualizações de plugins disponíveis`,
  checkFailed: 'Não foi possível verificar atualizações',
  checkUnsupported: 'Este backend não pode verificar atualizações de plugins. Atualize o Hermes para habilitar',
  autoUpdate: 'Atualização automática',
  autoUpdateTip: (hours: number) =>
    `Aplica atualizações de plugins automaticamente quando o gateway verifica (a cada ${hours} h). O código atualizado carrega em novas sessões.`,
  autoUpdateFailed: 'Não foi possível alterar a atualização automática de plugins'
}

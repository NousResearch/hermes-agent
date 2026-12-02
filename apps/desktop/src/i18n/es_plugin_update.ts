import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const esPluginUpdate: PluginUpdateTranslations = {
  updateDesktopPartial: name => `${name} se actualizó en el agente, pero no se pudo actualizar su parte Desktop. Vuelve a instalarla.`,
  desktopOwnerMismatch: (owner, actual, expected) => `La parte Desktop procede de ${owner} @ ${actual}; este servidor usa ${expected}.`,
  desktopByteConflict: owner => `La parte Desktop de ${owner} difiere de la copia de este ordenador.`,
  desktopLinkedConflict: owner => `La parte Desktop es una copia local enlazada (${owner}); puede diferir de este servidor.`,
  desktopUseLocal: 'Usar la copia de este ordenador',
  desktopReinstall: backend => `Reinstalar desde ${backend}`,
  desktopReplaceLinked: backend => `Reemplazar mi copia enlazada por la de ${backend}`,
  desktopRemoveOrphan: 'Eliminar la parte Desktop huérfana',
  folderAccess: {
    title: 'Acceso a carpetas',
    hint: (name: string) => `${name} puede leer y modificar archivos en estas carpetas. Revocar el acceso surte efecto al instante.`,
    revoke: 'Revocar',
    revokeLabel: (path: string) => `Revocar el acceso a ${path}`,
    revoked: (name: string, path: string) => `${name} ya no puede usar ${path}.`,
    revokeFailed: (name: string) => `No se pudo revocar el acceso a carpetas de ${name}`,
    pickerTitle: (name: string) => `Elige una carpeta para ${name}`,
    pickerButton: 'Permitir acceso',
    refusedProtected: (name: string) =>
      `${name} no puede usar esa carpeta: contiene ajustes, claves o datos de plugins de Hermes. Elige una carpeta que no los contenga.`,
    loadFailed: (name: string) => `No se pudieron cargar las carpetas compartidas con ${name}.`
  },
  updateToPin: (sha: string) => `Actualizar a ${sha}`,
  updateFailed: (name: string) => `No se pudo actualizar ${name}`,
  updated: (name: string) =>
    `${name} se actualizó al commit fijado actual del catálogo. Reinicia el gateway para aplicarlo.`,
  updateConsentTitle: (name: string) => `${name} pide más`,
  updateConsentBody: (name: string, sha: string) =>
    `El nuevo commit fijado de ${name} en el catálogo (${sha}) añade superficies que la versión instalada no tiene. Aplícalo solo si confías en ellas:`,
  updateConsentConfirm: 'Aplicar actualización',
  updateScanTitle: (name: string) => `El análisis de seguridad marcó ${name}`,
  updateScanBody: (name: string, count: number) =>
    `La actualización de ${name} recibió el veredicto «precaución» (${count} ${count === 1 ? 'hallazgo' : 'hallazgos'}). Se analiza cada actualización. Aplícala solo si confías en la fuente:`,
  updateScanMore: (count: number) => `+ ${count} más`,
  updateScanConfirm: 'Actualizar de todos modos',
  updateScanBlocked: (name: string) =>
    `El análisis de seguridad bloqueó la actualización de ${name} (veredicto «peligroso»). No se puede omitir.`,
  updatedGit: (name: string) => `${name} se actualizó al último commit.`,
}

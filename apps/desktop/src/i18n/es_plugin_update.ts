import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const esPluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Capacidades del host',
  pinInspectionFailed: (pin, reason) => `No se pudo inspeccionar el commit ${pin}: ${reason}`,
  pinInspectionMismatch: pin => `El commit ${pin} no se ha inspeccionado. Reintenta la revisión antes de instalar.`,
  folderAccess: {
    title: 'Acceso a carpetas',
    hint: (name: string) =>
      `${name} puede leer y modificar archivos en estas carpetas. Revocar el acceso surte efecto al instante.`,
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
  leftoverAccess: {
    title: 'Quedan accesos guardados',
    message: (name: string, ids: string) =>
      `${name} se eliminó, pero aún hay acceso a carpetas o páginas guardado para: ${ids}. No se conoce ningún plugin instalado que lo use.`,
    uncertain: 'Puede pertenecer a otro plugin.',
    clear: 'Borrar acceso',
    cleared: 'Acceso guardado borrado.',
    clearFailed: 'No se pudo borrar el acceso guardado'
  },
  updateToPin: (sha: string) => `Actualizar a ${sha}`,
  updateFailed: (name: string) => `No se pudo actualizar ${name}`,
  updateDesktopHalfFailed: (name: string, reason: string) =>
    `${name} se actualizó en Hermes, pero su página en esta app no: ${reason}`,
  updated: (name: string) =>
    `${name} se actualizó al commit fijado actual del catálogo. Reinicia el gateway para aplicarlo.`,
  updateConsentTitle: (name: string) => `${name} pide más`,
  updateConsentBody: (name: string, sha: string) =>
    `El nuevo commit fijado de ${name} en el catálogo (${sha}) añade superficies que la versión instalada no tiene. Aplícalo solo si confías en ellas:`,
  updateConsentConfirm: 'Aplicar actualización',
  updateReviewBody: (name: string, sha: string) =>
    `La actualización de ${name} (${sha}) necesita tu aprobación. Aplícala solo si confías en el plugin.`,
  updateReviewPackages: (packages: string) => `Instala paquetes de Python: ${packages}`,
  updateReviewPackaging: 'Instala paquetes de Python declarados en su pyproject.toml',
  updateReviewTurnsOn: (name: string) => `Activa ${name}, que ahora no está activado.`,
  updateReviewChanged: 'La actualización cambió después de tu revisión, así que no se instaló nada.',
  updateScanTitle: (name: string) => `El análisis de seguridad marcó ${name}`,
  updateScanBody: (name: string, count: number) =>
    `La actualización de ${name} recibió el veredicto «precaución» (${count} ${count === 1 ? 'hallazgo' : 'hallazgos'}). Se analiza cada actualización. Aplícala solo si confías en la fuente:`,
  updateScanMore: (count: number) => `+ ${count} más`,
  updateScanConfirm: 'Actualizar de todos modos',
  updateScanBlocked: (name: string) =>
    `El análisis de seguridad bloqueó la actualización de ${name} (veredicto «peligroso»). No se puede omitir.`,
  updatedGit: (name: string) => `${name} se actualizó al último commit.`
}

import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const esSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: 'Enlaces compartidos',
  intro:
    'Chats que este agente publicó con un plugin para compartir. Revocar elimina la copia pública; Olvidar solo quita el registro de esta lista y el enlace sigue funcionando.',
  emptyTitle: 'No hay enlaces compartidos',
  emptyDesc: 'Los chats que compartes con /share (plugin Session Share) aparecen aquí.',
  unsupported: 'Este Hermes aún no puede listar enlaces compartidos. Actualízalo para gestionarlos aquí.',
  failedLoad: 'No se pudieron cargar los enlaces compartidos',
  selectAll: 'Seleccionar todos los enlaces activos',
  revoke: 'Revocar',
  retry: 'Reintentar',
  retryFailed: 'Reintentar los fallidos',
  check: 'Comprobar',
  checkFailed: 'No se pudo comprobar el enlace',
  forget: 'Olvidar',
  forgetTitle: '¿Olvidar este registro?',
  forgetBody: 'Solo esta lista lo olvida. El enlace sigue siendo público para quien lo tenga.',
  forgetFailed: 'No se pudo olvidar el registro',
  revokeFailed: 'No se pudieron revocar los enlaces',
  recipientCopies: 'Quien ya abrió un enlace puede haber guardado una copia; revocar no puede eliminarla.',
  statusShared: 'Compartido',
  statusRevoked: 'Revocado',
  verifiedLive: 'El enlace abre',
  verifiedGone: 'El enlace ya no abre',
  audienceLink: 'Cualquiera con el enlace',
  revokeConfirmTitle: n => `¿Revocar ${n} enlace${n === 1 ? '' : 's'} compartido${n === 1 ? '' : 's'}?`,
  revokeSelected: n => `Revocar ${n}`,
  revokedCount: n => `${n} enlace${n === 1 ? ' revocado' : 's revocados'}.`,
  partialFailure: (failed, total) =>
    `${failed} de ${total} no se pudieron revocar. Siguen compartidos; reintenta cuando el proveedor esté disponible.`,
  lastError: message => `El último intento falló: ${message}`,
  chats: n => `${n} chat${n === 1 ? '' : 's'}`,
  select: id => `Seleccionar ${id}`
}

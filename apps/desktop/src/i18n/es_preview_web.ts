import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The in-app browser pane's copy (`preview.web`), composed by es.ts.
export const esPreviewWeb: TranslationOverride<Translations['preview']['web']> = {
  embeddedPreviewHint:
    'Algunos sitios bloquean las vistas previas incrustadas. Abre la página original en una pestaña del navegador.',
  appFailedToBoot: 'La app de vista previa no arrancó',
  serverNotFound: 'Servidor no encontrado',
  siteSignInTitle: 'Inicia sesión en este sitio',
  siteSignInBody:
    'Este sitio pide un nombre de usuario y una contraseña. La solicitud viene del sitio, no de Hermes.',
  siteSignInUser: 'Nombre de usuario',
  siteSignInPassword: 'Contraseña',
  siteSignInRetry: 'El sitio no aceptó ese nombre de usuario y contraseña. Inténtalo de nuevo.',
  siteSignInSubmit: 'Iniciar sesión',
  siteSignInPopup: 'Lo pide la ventana que abrió esta página.',
  leaveTitle: '¿Salir de esta página?',
  leaveAsk: {
    back: 'Si vuelves atrás, puedes perder lo que escribiste en esta página.',
    close: 'Si cierras esta pestaña, puedes perder lo que escribiste en esta página.',
    forward: 'Si avanzas, puedes perder lo que escribiste en esta página.',
    open: address => `Si abres ${address}, puedes perder lo que escribiste en esta página.`,
    reload: 'Si recargas, puedes perder lo que escribiste en esta página.'
  },
  leaveConfirm: 'Salir',
  leaveGone: 'La página a la que ibas ya no está en el historial de esta pestaña. Sigues en la misma página.',
  leaveStay: 'Quedarse',
  permissionAsk: {
    camera: 'Este sitio quiere usar tu cámara.',
    microphone: 'Este sitio quiere usar tu micrófono.',
    both: 'Este sitio quiere usar tu cámara y tu micrófono.'
  },
  permissionAllow: 'Permitir',
  permissionBlock: 'Bloquear',
  permissionLasts: 'El permiso vale para este sitio hasta que cierres la aplicación.',
  permissionSystemRefused:
    'Este equipo no deja que Hermes use la cámara o el micrófono. Permítelo en los ajustes de privacidad del sistema y vuelve a cargar la página.',
  captureAway: {
    camera: (site: string) => `${site} puede usar tu cámara`,
    microphone: (site: string) => `${site} puede usar tu micrófono`,
    both: (site: string) => `${site} puede usar tu cámara y tu micrófono`
  },
  captureShow: 'Mostrar página',
  captureEnd: 'Detener',
  captureStop: {
    camera: 'Esta página puede usar tu cámara. Haz clic para detenerlo y volver a cargar la página.',
    microphone: 'Esta página puede usar tu micrófono. Haz clic para detenerlo y volver a cargar la página.',
    both: 'Esta página puede usar tu cámara y tu micrófono. Haz clic para detenerlo y volver a cargar la página.'
  },
  certificateTitle: 'El certificado de este sitio no es de confianza',
  certificateBody: 'Nada en este equipo avala la identidad de este sitio, así que la página no se abrió.',
  certificateLocalBody:
    'Nada en este equipo avala este certificado. Es habitual en un servidor de tu propio equipo o red. Ábrelo solo si conoces el servidor; dura hasta que cierres la aplicación.',
  certificateOpenAnyway: 'Abrir de todos modos',
  remoteLoopback:
    'Esta dirección apunta al equipo que ejecuta tu agente, no a este. El panel del navegador carga las páginas localmente, así que un servidor de desarrollo remoto necesita un reenvío de puertos o un nombre de host accesible.',
  failedToLoad: 'No se pudo cargar la vista previa',
  tryAgain: 'Intentar de nuevo',
  restarting: 'Hermes se está reiniciando...',
  askRestart: 'Pedir a Hermes que reinicie el servidor',
  lookingRestart: taskId => `Hermes está buscando un servidor de vista previa para reiniciar (${taskId})`,
  restartingTitle: 'Reiniciando servidor de vista previa',
  restartingMessage: 'Hermes está trabajando en segundo plano. Mira la consola de vista previa para ver el progreso.',
  startRestartFailed: message => `No se pudo iniciar el reinicio del servidor: ${message}`,
  restartFailed: 'Falló el reinicio del servidor',
  hideConsole: 'Ocultar consola de vista previa',
  showConsole: 'Mostrar consola de vista previa',
  hideDevTools: 'Ocultar DevTools de vista previa',
  openDevTools: 'Abrir DevTools de vista previa',
  zoom: 'Zoom',
  zoomIn: 'Acercar',
  zoomOut: 'Alejar',
  resetZoom: (percent: number) => `Restablecer zoom (${percent} %)`,
  goBack: 'Atrás',
  goForward: 'Adelante',
  reload: 'Recargar página',
  address: 'Dirección',
  addressPlaceholder: 'Busca o introduce una dirección',
  stopLoading: 'Detener la carga',
  searchWeb: text => `Buscar «${text}» en la web`,
  recentPages: 'Páginas recientes',
  clearRecentPages: 'Borrar todo',
  removeRecentPage: page => `Quitar ${page}`,
  blankPageBody: 'Escribe una dirección arriba para navegar o pide a Hermes que abra una página.',
  finishedRestarting: message =>
    `Hermes terminó de reiniciar el servidor de vista previa${message ? `: ${message}` : ''}`,
  failedRestarting: message => `Falló el reinicio del servidor: ${message}`,
  unknownError: 'error desconocido',
  restartedTitle: 'Servidor de vista previa reiniciado',
  reloadingNow: 'Recargando la vista previa ahora.',
  restartFailedTitle: 'Falló el reinicio de la vista previa',
  restartFailedMessage: 'Hermes no pudo reiniciar el servidor.',
  stillWorking:
    'Hermes sigue trabajando, pero aún no llegó ningún resultado de reinicio. Puede que el comando del servidor siga en primer plano.',
  workspaceReloading: 'El espacio de trabajo cambió, recargando vista previa',
  fileChanged: url => `Archivo cambiado, recargando vista previa: ${url}`,
  filesChanged: (count, url) => `${count} cambios de archivo, recargando vista previa: ${url}`,
  watchFailed: message => `No se pudo vigilar el archivo de vista previa: ${message}`,
  moduleMimeDescription:
    'Los scripts de módulo se están sirviendo con el tipo MIME incorrecto. Normalmente significa que un servidor de archivos estáticos sirve una app Vite/React en lugar del dev server del proyecto.',
  loadFailedConsole: (code, message) => `Carga fallida${code ? ` (${code})` : ''}: ${message}`,
  unreachableDescription: 'No se pudo acceder a la página de vista previa.',
  openTarget: url => `Abrir ${url}`,
  fallbackTitle: 'Vista previa',
  annotate: 'Anotar',
  annotateOn: 'Dejar de anotar',
  annotateNeedPage: 'Primero abre una página en el navegador integrado.',
  annotateFailed: 'No se pudo iniciar el modo de anotación',
  annotateLost:
    'La página no indicó dónde está eso, así que no se creó ningún comentario. Prueba con algo que esté al lado.',
  commenting: 'Comentando',
  addComments: (count: number) => (count === 1 ? 'Añadir 1 comentario' : `Añadir ${count} comentarios`),
  commentPlaceholder: 'Añade un comentario...',
  commentTitle: (n: number) => `Comentario ${n}`,
  saveComment: 'Guardar',
  cancelComment: 'Cancelar comentario',
  vaultFill: 'Rellenar un inicio de sesión guardado',
  vaultTitle: site => `Inicios de sesión guardados para ${site}`,
  vaultLoading: 'Cargando inicios de sesión guardados…',
  vaultEmpty: 'No hay ningún inicio de sesión guardado para este sitio',
  vaultUnlock: name => `Desbloquear ${name}`,
  vaultOpenSettings: 'Abrir los ajustes de la bóveda de credenciales',
  vaultFilled: label => `Se rellenó ${label}. Revisa el formulario y luego inicia sesión.`,
  vaultFillFailed: 'No se pudo rellenar el inicio de sesión',
  vaultLoadFailed: 'No se pudieron cargar los inicios de sesión guardados',
  vaultPageNotReady: 'La página aún se está cargando. Vuelve a intentarlo cuando termine.'
}

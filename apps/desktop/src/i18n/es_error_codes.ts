import type { Translations } from './types'

type ThreadCopy = Translations['assistant']['thread']

// The error card's per-code title and body (lib/error-surface-copy.ts), keyed by error_surface.code.
export const esErrorCodes: Partial<ThreadCopy['errorCodes']> = {
  compression_deferred: {
    title: 'Primero hay que resumir este chat',
    body: 'Hermes acorta un chat largo antes de poder responder. No se pierde nada. Vuelve a enviar tu mensaje en un momento.',
    bodyNoRetry: 'Es posible que ya se hayan ejecutado algunas herramientas. Revisa los resultados antes de continuar.'
  },
  cron_session_read_only: {
    title: 'Este chat pertenece a una tarea programada',
    body: 'Solo ejecuta esa tarea, así que tu mensaje no se ejecutó. Empieza un chat nuevo para enviarlo.'
  },
  session_read_only: {
    title: 'Este chat es de solo lectura',
    body: 'Es historial guardado que Hermes puede mostrar pero no continuar, así que tu mensaje no se ejecutó. Empieza un chat nuevo para enviarlo.'
  },
  workspace_unavailable: {
    title: 'La carpeta de este chat ya no existe',
    body: 'La carpeta en la que trabaja este chat se movió o se eliminó, así que tu mensaje no se ejecutó. Vuelve a crear la carpeta o usa «Mover a proyecto» para darle otra al chat, y vuelve a intentarlo.'
  },
  launch_credentials_unavailable: {
    title: 'La clave de API de este chat cambió',
    body: 'Este chat se inició con una clave de API que desde entonces cambió o se eliminó, así que tu mensaje no se envió. Un chat abierto nunca cambia por sí solo a otra clave. Usa «Iniciar sesión nueva» para usar tu clave actual.'
  },
  local_model_not_found: {
    title: (_provider, model) => `${model || 'Este modelo local'} no se encontró en este equipo`,
    body: 'Puede que se haya eliminado o que el nombre esté mal escrito. Tu mensaje no se envió a ningún modelo. Elige otro modelo.'
  },
  local_pick_pending: {
    title: 'El cambio al modelo local no ha terminado',
    body: 'Tu mensaje no se envió a ningún modelo. Reintenta para terminar el cambio y confírmalo si se te pide, o elige otro modelo.'
  },
  local_runtime_unavailable: {
    title: 'No se puede acceder al servidor de modelos local',
    body: 'El servidor de modelos local aún no está en ejecución: puede que todavía se esté iniciando. Reintenta en un momento o cambia a otro modelo.',
    bodyNoRetry:
      'En la app de escritorio de Hermes, elige «Instalar entorno» si falta o «Encender» si ya está instalado. También puedes ejecutar `hermes model` en una terminal o cambiar de modelo.'
  },
  data_policy_denied: {
    title: 'Este chat necesita un modelo que no se entrene con tus datos',
    body: (provider, model) =>
      `Este chat contiene un resultado de una app conectada. ${model || 'Este modelo'} en ${provider} puede entrenarse con tus datos, así que Hermes no lo envió. Elige un modelo que no lo haga o empieza un chat nuevo.`
  }
}

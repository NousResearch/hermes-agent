import type { TranslationOverrides } from './define-locale'
import { esDesktopCommands } from './es_desktop_commands'
import { esSessionCommands } from './es_session_commands'

// Shell notices (remote-display toast, butterbar, keep-awake offer), spread into es.ts.
export const esNotices = {
  remoteDisplayBanner: {
    message: reason =>
      `Renderizado por software activo — se detectó una pantalla remota (${reason}). Se desactivó la aceleración por GPU para evitar parpadeos.`
  },
  previewDraft: {
    discardTitle: '¿Descartar los cambios sin guardar?',
    discardBody: label => `${label} tiene cambios sin guardar. Si los descartas, no podrás recuperarlos.`,
    discardConfirm: 'Descartar cambios'
  },
  butterbar: {
    goTo: (index, total) => `Mostrar aviso ${index} de ${total}`,
    legal: {
      before: 'El uso de Hermes Agent está sujeto a nuestros ',
      terms: 'Términos del servicio',
      between: ' y a nuestra ',
      privacy: 'Política de privacidad',
      after: '.'
    }
  },
  promptNotices: {
    legacySendUnconfirmed:
      'Este servidor no pudo confirmar el envío anterior de este mensaje, así que es posible que ya se haya ejecutado. Revisa la conversación antes de volver a enviarlo.',
    restoredDraftAttachmentsDropped:
      'Los adjuntos de tu mensaje no enviado no se restauraron. Vuelve a adjuntarlos antes de enviarlo.',
    mcpReloadDeferred:
      'Este chat está ocupado: el cambio de MCP se aplica cuando termine su turno y MCP se recargue de nuevo, o al volver a abrir el chat',
    mcpReloadUnavailable: servers => `No se conectó: ${servers}`,
    compactedTurnUnavailable:
      'Ese mensaje se resumió al comprimir el chat, así que ya no se puede restaurar ni editar.',
    staleTurnUnavailable: 'Ese mensaje ya no está en el historial de este chat.',
    reviewTrashed: count =>
      count === 1
        ? 'Se movió 1 archivo nuevo a la papelera. Puedes restaurarlo desde allí.'
        : `Se movieron ${count} archivos nuevos a la papelera. Puedes restaurarlos desde allí.`,
    sessionCommands: esSessionCommands,
    desktopCommands: esDesktopCommands
  },
  keepAwakeOffer: {
    title: 'Tu equipo entró en suspensión mientras Hermes trabajaba',
    message:
      'Hermes puede mantener tu equipo activo mientras se ejecuta una tarea. La pantalla se sigue apagando, y con batería el equipo aún puede entrar en suspensión.',
    action: 'Mantener activo mientras trabaja'
  },
  freePlanLimit: {
    title: 'Has agotado tu cuota gratuita',
    body: time =>
      (time ? `Próxima renovación de tu cuota gratuita: ${time}. ` : '') +
      'Los planes cuestan desde 20 USD al mes e incluyen una cuota que puedes usar con cualquier modelo. Hermes sigue trabajando en la nube aunque apagues el ordenador.',
    status: time => (time ? `Cuota gratuita agotada · Próxima renovación: ${time}` : 'Cuota gratuita agotada'),
    viewPlans: 'Ver planes',
    sendWhenResets: 'Enviar cuando se renueve la cuota',
    sendsAt: time => `Envío programado: ${time}`,
    welcomeBack: '¡Hola de nuevo! ¿Quieres que envíe tu mensaje anterior?',
    sendPrompt: 'Enviar el mensaje anterior'
  },
  billingBlock: {
    titleNous: 'Sin créditos de Nous',
    titleProvider: provider => `Sin créditos — ${provider}`,
    fallbackMessage: 'Tu cuenta se quedó sin créditos. Añade créditos para continuar.',
    openBilling: 'Abrir facturación',
    addCredits: 'Añadir créditos',
    dismiss: 'Descartar'
  }
} satisfies Pick<
  TranslationOverrides,
  'remoteDisplayBanner' | 'previewDraft' | 'butterbar' | 'promptNotices' | 'keepAwakeOffer' | 'billingBlock' | 'freePlanLimit'
>

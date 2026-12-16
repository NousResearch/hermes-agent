import type { MeetCopy } from './types_meet'

export const esMeet = {
  menuItem: 'Notas de reunión…',
  title: 'Notas de reunión',
  description:
    'Notas sin bot para una conversación en la sala. No se captura, instala ni envía nada hasta que empieces, y las notas nunca se envían automáticamente.',
  modesHeading: 'Formas de tomar notas',
  modes: {
    typedNotes: 'Notas escritas',
    localMic: 'Grabación del micrófono, en la memoria de este dispositivo',
    localCall: 'Audio de llamadas en línea',
    cloudTranscription: 'Transcripción en la nube',
    joiningBot: 'Bot de reunión'
  },
  destination: {
    thisDevice: 'Se queda en este dispositivo',
    externalService: 'Se envía a un servicio externo',
    meetingParticipants: 'Se une a la reunión como participante visible'
  },
  permission: {
    microphone: 'Micrófono',
    systemAudio: 'Audio del sistema',
    meetingAdmission: 'Admisión a la reunión',
    externalAccount: 'Cuenta externa'
  },
  permissionsNone: 'No necesita permisos',
  providerLabel: (name: string) => `Usa ${name}`,
  reason: {
    noLocalRecorder: 'Desactivado: Hermes aún no tiene un grabador de reuniones en el dispositivo',
    noCallCapturePlugin: 'Desactivado: ningún plugin instalado captura el audio de llamadas',
    callCaptureInPlugin: (name: string) => `Inícialo desde ${name}`,
    cloudOffByDefault: 'Desactivado: la transcripción en la nube nunca se inicia desde aquí',
    botOffByDefault: 'Desactivado: ningún bot se une a tus reuniones desde aquí'
  },
  settingHeading: '¿Dónde están todos?',
  settingInRoom: 'Todos están aquí en la sala',
  settingRemote: 'Alguien se une a distancia',
  settingUnsure: 'No estoy seguro',
  consentLabel: 'Todos los presentes aceptaron que se tomen notas',
  recordingConsentLabel: 'Todas las personas presentes han aceptado que se grabe el audio y se tomen notas',
  refusal: {
    notInRoom: 'Aquí solo empiezan notas presenciales. Nada empieza en situaciones remotas o poco claras.',
    noConsent: 'Confirma que todos aceptaron antes de empezar.',
    modeUnavailable: 'Esta forma de tomar notas no está disponible.',
    ownerChanged: 'El perfil cambió desde que confirmaste. Vuelve a confirmar.',
    providerChanged: 'El proveedor de transcripción cambió desde que confirmaste. Vuelve a confirmar.',
    audioNotReady: 'Completa la prueba de audio antes de grabar.'
  },
  testMic: 'Probar micrófono',
  micWorksRecordingOff: (reason: string) => `Tu micrófono funciona. La grabación sigue desactivada — ${reason}`,
  start: 'Empezar notas',
  notesHeading: 'Notas',
  notesPlaceholder: 'Escribe notas aquí. Se quedan en este dispositivo.',
  notesUnsent: 'No se envían a ningún sitio. Cópialas cuando quieras.',
  copyNotes: 'Copiar notas',
  discardNotes: 'Descartar notas',
  ownerLocked: (owner: string) => `Estas notas pertenecen al perfil ${owner}. Vuelve a él para verlas.`,
  routeMismatch: (agent: string) =>
    `Este chat pertenece al perfil ${agent}, que no es el perfil activo de esta ventana. Las notas de reunión están desactivadas aquí: ábrelas desde un chat del perfil activo o cambia antes a ${agent}.`,
  startRecording: 'Empezar grabación y notas',
  recording: {
    heading: 'Grabación del micrófono',
    destination: 'Destino: solo la memoria de este dispositivo. Sin transcribir, sin subir, sin enviar a ningún modelo.',
    state: {
      starting: 'Iniciando…',
      recording: 'Grabando',
      paused: 'En pausa',
      stopped: 'Detenida',
      failed: 'Falló'
    },
    pause: 'Pausar',
    resume: 'Reanudar',
    stop: 'Detener',
    discard: 'Descartar grabación',
    playback: 'Reproducir grabación',
    receipt: (duration: string, size: string) => `Se grabaron ${duration} de audio del micrófono (${size}), en la memoria de este dispositivo. Sin transcribir. Subidas pendientes: 0.`,
    stopCause: {
      user: 'Detenida por ti.',
      hidden: 'Detenida porque se ocultó la ventana.',
      sleep: 'Detenida porque el equipo se suspendió o bloqueó.',
      ownerChanged: 'Detenida porque cambió el agente o el gateway.',
      disconnected: 'Detenida porque se desconectó el gateway.',
      deviceEnded: 'Detenida porque se desconectó el micrófono.',
      limit: 'Detenida al llegar al límite de tamaño o duración en memoria.',
      silence: 'Detenida tras un largo silencio.',
      failed: 'La grabación falló. No se conservó nada.'
    },
    dismissWarning: 'Al cerrar Notas de reunión se descarta esta grabación. No se guarda nada.',
    discardedNotice: 'La grabación se descartó al cerrar Notas de reunión. No se guardó ni envió nada.',
    ownerLocked: (profile: string) => `Para revisar la grabación, vuelve al perfil ${profile} en la conexión original.`,
    quiet: {
      toggle: 'Avisarme y luego detener la grabación si mi micrófono se queda en silencio',
      stopAfterLabel: 'Detener tras',
      minutes: minutes => `${minutes} min`,
      explain: 'Desactivado salvo que lo actives. Hermes solo comprueba el volumen del sonido que llega a este micrófono en esta grabación. No puede saber si otra persona está hablando. Recibes un aviso 1 minuto antes de detenerse, y pausar pausa el temporizador de silencio.',
      active: minutes => `Parada por silencio activada: avisa tras ${minutes - 1} min de silencio en este micrófono y se detiene a los ${minutes} min.`,
      warning: stopIn => `Este micrófono lleva un rato en silencio. La grabación se detendrá en ${stopIn} salvo que sigas grabando.`,
      keepRecording: 'Seguir grabando',
      unavailable: 'La parada por silencio está desactivada en esta grabación: no se pudo medir el nivel del micrófono.',
      stopped: minutes => `Detenida tras ${minutes} min de silencio en este micrófono, como elegiste antes de empezar.`
    }
  },
  reminder: {
    optIn: 'Avisarme cuando empiece una llamada',
    optInDetail: 'Cuando un plugin de reuniones o calendario de este agente informe que empieza una llamada, se mostrará un aviso para abrir las notas de reunión. No se graba nada ni se une a la llamada.',
    titled: (title: string) => `${title} está empezando`,
    untitled: 'Está empezando una llamada',
    detail: (source: string) => `Informado por ${source}. ¿Abrir notas de reunión?`,
    openNotes: 'Abrir notas',
    decline: 'Ahora no',
    unsupported: 'Esta pasarela no puede enviar recordatorios de llamadas. Actualiza Hermes en ella para usarlos.',
    failed: 'No se pudieron activar los recordatorios de llamadas. Hermes lo reintentará cuando la pasarela se reconecte.'
  }
} satisfies MeetCopy

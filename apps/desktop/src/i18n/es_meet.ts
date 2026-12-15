import type { MeetCopy } from './types_meet'

export const esMeet = {
  menuItem: 'Notas de reunión…',
  title: 'Notas de reunión',
  description:
    'Notas sin bot para una conversación en la sala. No se captura, instala ni envía nada hasta que empieces, y las notas nunca se envían automáticamente.',
  modesHeading: 'Formas de tomar notas',
  modes: {
    typedNotes: 'Notas escritas',
    localMic: 'Micrófono, transcrito en este dispositivo',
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
    localTranscriptionUnverified:
      'Desactivado: no se puede confirmar que la transcripción se quede en este dispositivo',
    noLocalRecorder: 'Desactivado: Hermes aún no tiene un grabador de reuniones en el dispositivo',
    transcriptionOnGateway: 'Desactivado: la transcripción se ejecuta en el gateway de Hermes, no en este dispositivo',
    transcriptionHosted: 'Desactivado: la transcripción usa un proveedor alojado',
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
  ownerLocked: (owner: string) => `Estas notas pertenecen al perfil ${owner}. Vuelve a él para verlas.`
} satisfies MeetCopy

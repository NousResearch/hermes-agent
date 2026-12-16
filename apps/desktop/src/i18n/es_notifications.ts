// Notification settings copy used when the desktop locale loads.
export const esNotifications = {
  title: 'Notificaciones',
  intro: 'Notificaciones del sistema operativo (no avisos dentro de la app). Por dispositivo.',
  enableAll: 'Activar notificaciones',
  enableAllDesc: 'Desactivado silencia todas las notificaciones siguientes.',
  focusedHint: 'Los avisos de finalización solo se activan cuando Hermes está en segundo plano.',
  kinds: {
    approval: {
      label: 'Se necesita aprobación',
      description: 'Un comando espera que lo apruebes o rechaces.'
    },
    input: {
      label: 'Se necesita información',
      description: 'Hermes hizo una pregunta o necesita una contraseña o un secreto.'
    },
    turnDone: {
      label: 'Respuesta lista',
      description: 'Terminó un turno mientras Hermes estaba en segundo plano.'
    },
    turnError: {
      label: 'El turno falló',
      description: 'Errores de turnos en segundo plano.'
    },
    backgroundDone: {
      label: 'Tarea en segundo plano finalizada',
      description: 'Se completó un comando de terminal en segundo plano.'
    },
    inbox: {
      label: 'Resultados de tareas programadas',
      description: 'Una tarea programada terminó y su resultado está en la bandeja de entrada.'
    },
    credits: {
      label: 'Avisos de crédito',
      description: 'El acceso a los créditos se pausa o se restablece.'
    },
    plugin: {
      label: 'Notificaciones de complementos',
      description: 'Un complemento de escritorio envió una notificación mientras Hermes estaba en segundo plano.'
    }
  },
  browserPermission: {
    title: 'Notificaciones del navegador',
    allow: 'Permitir',
    states: {
      default:
        'Muestra avisos de este navegador mientras la pestaña está en segundo plano. Hasta que lo permitas, solo parpadea el título de la pestaña.',
      granted:
        'Permitido. Los avisos aparecen mientras esta pestaña está en segundo plano; el título de la pestaña también parpadea.',
      denied: 'Bloqueado en la configuración del sitio de este navegador. El título de la pestaña sigue parpadeando.',
      insecure: 'Requiere HTTPS, como Tailscale serve. Con HTTP simple solo parpadea el título de la pestaña.',
      unsupported: 'Este navegador no puede mostrar notificaciones. El título de la pestaña sigue parpadeando.'
    }
  },
  phonePresence: {
    title: 'Este equipo para notificaciones del teléfono',
    description: 'Lo que esta ventana le dice a Hermes sobre si estás aquí. Un plugin de notificaciones del teléfono decide qué hacer con ello.',
    unsupported: 'En este backend, las notificaciones del teléfono no dependen de tu actividad.',
    disconnected: 'Sin conexión.',
    watchingComputer: (time: string) => `Mientras haya una conversación abierta en esta ventana, Hermes sabe cuándo usaste este equipo por última vez. Última entrada hace ${time}.`,
    watchingWindow: (time: string) => `Mientras haya una conversación abierta en esta ventana, Hermes sabe cuándo usaste esta ventana por última vez. Última entrada hace ${time}.`,
    watchingWindowNoInput: 'Mientras haya una conversación abierta en esta ventana, Hermes sabe cuándo usaste esta ventana por última vez. Aún no se ha detectado ninguna entrada.'
  },
  test: 'Enviar notificación de prueba',
  testTitle: 'Hermes',
  testBody: 'Las notificaciones funcionan.',
  testSent:
    'Prueba enviada. Si no aparece nada, revisa los permisos de notificaciones del sistema operativo y el modo Concentración o No molestar.',
  testUnsupported: 'Este sistema no admite notificaciones nativas.',
  route: {
    title: 'Dónde llegan los avisos',
    desktop: {
      shown: 'Este equipo: mostrado. Los avisos reales aparecen cuando Hermes está en segundo plano o el chat no está en pantalla.',
      shownButOff: 'Este equipo: la prueba se mostró, pero las notificaciones están desactivadas, así que aquí no aparecerán avisos reales.',
      notShown: 'Este equipo: no se mostró. Este sistema no admite notificaciones nativas.'
    },
    phone: {
      held: 'Teléfono: Estás activo en este equipo, así que un plugin de notificaciones del teléfono que siga la actividad retendría su aviso.',
      mayAlert: 'Teléfono: No estás usando este equipo, así que un plugin de notificaciones del teléfono puede avisar.',
      notReported: 'Teléfono: desconocido. Esta ventana no le está diciendo a Hermes si estás aquí ahora.'
    },
    phoneUnconfirmed: 'Hermes no puede confirmar que haya un teléfono vinculado ni que haya recibido algo.'
  },
  muteSoundsTitle: 'Silenciar sonidos de la interfaz',
  muteSoundsDesc:
    'Silencia los avisos automáticos de finalización, activación y reflexión, la respuesta háptica y los sonidos de las notificaciones del sistema. Las vistas previas de sonido y las respuestas habladas siguen reproduciéndose.',
  completionSoundTitle: 'Sonido de finalización',
  completionSoundDesc:
    'Reproduce un sonido cuando termina el turno de un agente. Elige un ajuste predefinido y pruébalo aquí.',
  completionSoundPreview: 'Vista previa',
  completionSoundVolumeTitle: 'Volumen del sonido de finalización',
  completionSoundVolumeDesc: 'Ajusta el volumen con el que se reproduce el sonido al terminar un turno.'
}

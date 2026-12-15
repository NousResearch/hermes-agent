export const esSharedMetrics = {
  consentTitle: '¿Compartir estadísticas de uso?',
  dialogTitle: 'Estadísticas de uso',
  consentBody:
    'Hermes puede contar cómo lo usas: duración de las sesiones, qué modelos y herramientas se ejecutan y cuándo algo falla. Nunca registra tus mensajes, archivos, rutas ni textos de error.',
  whatIsCollected: 'Qué se cuenta',
  collectedActivity: 'Sesiones: duración, resultado, tipo de error, tiempo activo por día',
  collectedModels: 'Modelos, totales de tokens, rutas de Welcome o Portal, reintentos y rutas alternativas. También: origen de las instalaciones, tareas interrumpidas y estado del envío de métricas',
  collectedNames: 'Funciones: herramientas integradas, comandos y áreas de la app usados, ajustes cambiados o desactivados. Diseño diario: interfaz clásica o rediseñada, estilo guardado de la barra lateral y densidad de la interfaz y de la lista de sesiones (incluidos los valores predeterminados)',
  collectedMilestones:
    'Configuración: qué pasos se completaron, conexiones con proveedores, cuántos skills, plugins y tareas',
  collectedReliability:
    'Estado de la app: fallos, velocidad de inicio y de respuesta, actualizaciones, conexiones de mensajería, cuántos gateways de cada tipo conectas, cómo inician sesión y arrancan, y si la conexión funciona',
  collectedUsage:
    'Calidad del agente: ediciones fallidas, llamadas a herramientas rotas, bucles atascados, coste por tarea',
  collectedMachine: 'Equipo: sistema operativo, rango de RAM, tipo de GPU, versión de Hermes, uso de modelos locales',
  sending:
    'Si compartes, Hermes envía las estadísticas a Nous una vez al día con un ID aleatorio para este perfil. Salvo un aviso único de que Hermes se instaló, las estadísticas de antes de aceptar nunca se envían. Puedes cambiarlo cuando quieras en Configuración.',
  readDocs: 'Leer todos los detalles',
  share: 'Compartir con Nous',
  off: 'No, gracias',
  saveFailed: 'No se pudo guardar tu elección',
  sendLabel: 'Compartir estadísticas de uso con Nous',
  sendDesc:
    'Solo recuentos, enviados una vez al día con un ID aleatorio para este perfil. Nunca tus mensajes, archivos, rutas ni textos de error.',
  unavailable: 'Actualiza el backend de Hermes para cambiar este ajuste.',
  stripBody: 'Solo recuentos. Nunca tus mensajes ni archivos.',
  stripReaskBody:
    'Te lo preguntamos de nuevo: una versión anterior podía guardar «No, gracias» antes de que vieras esta pregunta.',
  stripChoices: { share: 'Compartir con Nous', off: 'No, gracias' },
  stripDetails: 'Detalles',
  hostedReceipt: {
    title: '¿Avisar a Nous Portal de tu primera respuesta?',
    body:
      'Portal inició este agente. Si lo permites, esta pestaña avisará una vez a Portal de que tu agente respondió. Portal lo vincula a tu cuenta de Nous mediante su cookie de inicio de sesión. No se envían mensajes ni identificadores. Es independiente de las estadísticas de uso.',
    allow: 'Permitir',
    decline: 'No, gracias'
  }
}

import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const esLocalModels: TranslationOverride<Translations['settings']['localModels']> = {
  connectionChanged: 'Cambió la conexión de los modelos locales',
  title: 'Modelos locales',
  runtimeTitle: 'Entorno local',
  runtimeReady: backend => `Listo · ${backend}`,
  serverRunning: 'En ejecución',
  runtimeInstalled: 'Entorno llama.cpp instalado',
  runtimeInstalledDetail: (tag, backend) =>
    `Compilación ${tag}, backend ${backend}. Hermes inicia y gestiona el servidor por ti.`,
  installTitle: 'Instalar el entorno local',
  installDetail:
    'Descarga el motor de inferencia llama.cpp (unos cientos de MB). Los modelos que descargues se ejecutan por completo en este equipo: sin cuenta y sin que nada salga de tu computadora.',
  installAction: 'Instalar entorno',
  installing: 'Instalando el entorno…',
  installFailed: 'Falló la instalación del entorno',
  hardwareTitle: 'Este equipo',
  hardwareTitleOn: machine => `Hardware de ${machine}`,
  installDetailOn: machine =>
    `Descarga el motor de inferencia llama.cpp (unos cientos de MB) en ${machine}. Los modelos que descargues se ejecutan por completo en ${machine}, sin cuenta.`,
  quickstartDetailOn: (model, size, machine) =>
    `Un clic lo configura todo en ${machine}: el motor local, ${model} (${size} de descarga) y tu modelo predeterminado para chats nuevos.`,
  quickstartDetailReadyOn: (model, machine) =>
    `Un clic convierte ${model} en tu modelo predeterminado para chats nuevos. Todo se ejecuta en ${machine}.`,
  hardwareLoading: 'Comprobando tu hardware…',
  vram: label => `${label} de memoria de GPU`,
  ram: label => `${label} de RAM`,
  unifiedMemory: 'Memoria unificada',
  modelsTitle: 'Modelos',
  recommended: 'Recomendado',
  recommendedReason: {
    'product-default': 'El modelo predeterminado para este equipo, elegido por su fabricante.',
    'best-quality-resident':
      'El modelo de mayor calidad que se ejecuta por completo en tu GPU a máxima velocidad. La selección equilibra la calidad con la velocidad prevista en este hardware.',
    'speed-gated-quality':
      'Cabe un modelo de mayor calidad en este equipo, pero respondería demasiado lento por el ancho de banda de su memoria; este es el mejor modelo que se mantiene rápido.'
  },
  missingDefaultTitle: 'Falta tu modelo predeterminado',
  missingDefaultDetail: (model: string) =>
    `Los chats nuevos están configurados para usar ${model}, pero su archivo ya no está en el disco. Elige otro modelo o descárgalo de nuevo.`,
  detectedServerTitle: 'Los chats nuevos usan otro servidor local',
  detectedServerDetail: (model: string, server: string) =>
    `${model} no está guardado en Hermes. Los chats nuevos van al llama-server en ${server}, que puede estar ejecutando otro modelo. Si no es lo que quieres, elige otro modelo.`,
  noRecommendationTitle: 'No hay recomendación automática para este equipo',
  noRecommendationDetail:
    'La configuración automática requiere un modelo seleccionado que se ejecute por completo en la memoria de la GPU o unificada a máxima velocidad. Aun así, puedes elegir un modelo abajo o explorar más modelos.',
  noRecommendationAction: 'Explorar modelos',
  downloaded: 'Descargado',
  downloadAction: size => `Descargar · ${size}`,
  downloadProgress: (done, total) => `Descargando ${done} de ${total}`,
  downloadDoneToast: model => `${model} está listo.`,
  installDoneToast: 'Entorno local instalado y listo.',
  quickstartTitle: 'Ejecutar un modelo en este equipo',
  quickstartDetail: (model, size) =>
    `Un clic lo configura todo: el motor local, ${model} (${size} de descarga) y tu modelo predeterminado para chats nuevos. Nada sale de este equipo.`,
  quickstartDetailReady: model =>
    `Un clic convierte ${model} en tu modelo predeterminado para chats nuevos. Todo se ejecuta en este equipo.`,
  quickstartAction: 'Configurarlo por mí',
  quickstartConfigure: 'Prefiero elegir',
  quickstartDoneToast: model => `${model} está configurado: los chats nuevos se ejecutan en este equipo.`,
  quickstartFailed: 'Falló la configuración del modelo local',
  quickstartStageEngine: 'Motor',
  quickstartStageModel: 'Modelo',
  quickstartStageFinish: 'Finalizar',
  useAction: 'Usar',
  activePill: 'Predeterminado',
  updateTitle: 'Hay una actualización del motor',
  updateDetail: (next, current) =>
    `Hay una compilación más reciente de llama.cpp (${next}) lista para instalar; tienes ${current}. Los modelos siguen funcionando durante la descarga.`,
  updateSameBuildDetail: tag =>
    `Hermes ahora incluye llama.cpp ${tag} con archivos que necesita para funcionar. Al actualizar, el motor se vuelve a descargar; los modelos siguen funcionando durante la descarga.`,
  updateAction: 'Actualizar motor',
  updating: 'Actualizando el motor…',
  upToDateTitle: 'Motor actualizado',
  upToDateDetail: (tag, backend) => `Ejecutando llama.cpp ${tag} (${backend}), la compilación configurada.`,
  activeDetail: 'Los chats nuevos usan este modelo; se carga cuando envías tu primer mensaje',
  activeNotLoaded: 'Se carga con tu primer mensaje',
  loadedPill: 'En memoria',
  placementResident: 'todo en GPU',
  placementSpilled: 'parte en RAM',
  placementResidentTip:
    'Se ejecuta por completo en la memoria de la GPU con esta ventana de contexto: máxima velocidad.',
  placementSpilledTip:
    'Parte de este modelo se ejecuta desde la RAM del sistema: funciona, pero más lento. Una compilación más compacta o un contexto menor cabría por completo.',
  loadingPill: 'Cargando…',
  ejectTip: 'Liberar memoria de GPU (se vuelve a cargar con el siguiente mensaje)',
  ejected: 'Modelo descargado de memoria: memoria de GPU liberada.',
  ejectFailed: 'No se pudo descargar el modelo de memoria',
  stopServer: 'Apagar',
  startServer: 'Encender',
  runtimeRunningDetail:
    'El servidor local está en ejecución. Apagarlo libera toda la memoria de GPU e impide que los chats nuevos usen modelos locales hasta que lo vuelvas a encender.',
  serverStopped: 'Servidor local detenido: memoria de GPU liberada.',
  serverStarted: 'Servidor local en ejecución.',
  serverStopFailed: 'No se pudo detener el servidor local',
  serverStartFailed: 'No se pudo iniciar el servidor local',
  activating: 'Iniciando…',
  activateFailed: model => `No se pudo cambiar a ${model}`,
  activateDoneToast: model => `Los chats nuevos usan ${model}.`,
  downloadFailed: model => `Falló la descarga de ${model}`,
  pillFitsGpu: 'Cabe en tu GPU',
  pillUsesRam: 'Usa RAM del sistema',
  pillTooBig: 'Demasiado grande para este equipo',
  browseTitle: 'Buscar más modelos',
  browseHint:
    'Busca en todo Hugging Face. Los modelos que descargues aquí se ajustan automáticamente a tu equipo, pero no los hemos probado.',
  browsePlaceholder: 'Busca modelos por nombre o autor…',
  browseSearching: 'Buscando en Hugging Face',
  browseListing: 'Leyendo los archivos del modelo',
  browseShowFiles: 'Mostrar archivos',
  browseRefresh: 'Actualizar',
  browseDownloads: 'descargas',
  browseLikes: 'me gusta',
  browseGated: 'requiere iniciar sesión en Hugging Face',
  browseNoGguf: 'No se encontraron archivos de modelo compatibles.',
  browseFitUnknown: 'Ajuste desconocido',
  browseAlreadyDownloaded: 'Ya descargado.',
  addedByYou: 'Añadido por ti',
  browseDownloadStarted: 'Descargando {name}',
  browseDownloadAria: 'Descargar {name}',
  sideloadButton: 'Añadir archivo de modelo',
  sideloadTitle: 'Elige un archivo de modelo GGUF',
  sideloadDone: 'Se añadió {name}.',
  sideloadAlreadyPresent: 'Ya está en tu biblioteca.',
  pillFullContext: (max: string) => `Contexto completo de ${max}`,
  pillFullContextTip: 'Se ejecuta con la ventana de contexto completa del modelo desde el principio',
  pillUpTo: (max: string) => `Hasta ${max} de contexto`,
  pillGrowsTip: 'Crece automáticamente cuando tu conversación necesita más espacio',
  pillVision: 'Ve imágenes',
  deleteAction: 'Eliminar modelo',
  deleteConfirm: (model: string) => `¿Eliminar ${model} del disco?`,
  deleted: (model: string) => `${model} eliminado.`,
  deleteFailed: 'Error al eliminar'
}

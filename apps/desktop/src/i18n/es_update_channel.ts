export const esUpdateChannel = {
  title: 'Canal de actualizaciones',
  backendTitle: 'Canal de actualizaciones del backend',
  description:
    'Estable instala solo versiones publicadas. Canary sigue las compilaciones preliminares nocturnas. Cada commit sigue la rama main a medida que llegan cambios.',
  stable: 'Versiones estables',
  main: 'Cada commit',
  stableConfirmTitle: '¿Cambiar a versiones estables?',
  stableConfirmBody:
    'Hermes pasará a la última versión publicada, que puede ser más antigua que el código que usas ahora. Los datos escritos por código más nuevo podrían no leerse bien, así que haz una copia antes.',
  stableConfirm: 'Cambiar a estable',
  failed: 'No se pudo cambiar el canal de actualizaciones',
  detailsLabel: 'Canal',
  branch: (b: string) => `Rama: ${b}`,
  change: 'Cambiar',
  latestRelease: (v: string) => `Tienes la última versión estable (${v}).`,
  rollbackTitle: (v: string) => `Volver a la versión estable ${v}`,
  rollbackBody: (v: string) =>
    `Esta compilación es más reciente que la versión estable ${v}. Al instalarla, Hermes vuelve a esa versión.`,
  heldBody: (v: string) =>
    `Esta versión es más reciente que la versión estable ${v}, y tus sesiones ya usan su entorno de gateway, que ${v} no puede abrir. Hermes se queda en esta versión hasta que salga una versión estable más reciente.`,
  rollbackAction: (v: string) => `Volver a ${v}`,
  allChanges: 'Ver todos los cambios',
  packagedStableDescription:
    'Este paquete sigue las versiones estables. Instala Canary en paralelo para probar compilaciones preliminares nocturnas sin reemplazar esta aplicación.',
  packagedStoreDescription:
    'Microsoft Store gestiona las actualizaciones de esta compilación Estable. Canary es una instalación paralela independiente para probar compilaciones preliminares nocturnas.',
  packagedCanaryDescription:
    'Este paquete sigue las compilaciones preliminares nocturnas de Canary. Instala Estable en paralelo si también quieres versiones publicadas.',
  packagedChannelDescription: (c: string) =>
    `Este paquete está compilado para el canal ${c}. Instala Estable en paralelo si también quieres versiones publicadas.`,
  aboutCanary: 'Acerca de Canary',
  downloadCanary: 'Descargar Canary',
  downloadStable: 'Descargar Estable'
}

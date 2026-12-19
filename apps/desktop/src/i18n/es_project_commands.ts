import type { ProjectCommandsCopy } from './types_project_commands'

export const esProjectCommands: ProjectCommandsCopy = {
  menu: 'Comandos del proyecto',
  heading: project => `Comandos del proyecto · ${project}`,
  review: 'Revisar comandos del proyecto…',
  reviewChanged: 'Los comandos cambiaron. Revísalos…',
  reviewTitle: 'Revisar comandos del proyecto',
  reviewIntro: file =>
    `Estos comandos vienen de ${file}. Cada uno se ejecuta solo cuando lo eliges, en una pestaña de terminal nueva en este dispositivo.`,
  reviewChangedIntro: file =>
    `${file} cambió desde la última vez que confiaste en él. Revisa cada comando antes de confiar en esta versión.`,
  trust: 'Confiar en estos comandos',
  folder: 'Carpeta',
  environment: 'Entorno',
  platforms: 'Plataformas',
  allPlatforms: 'Todas',
  none: 'Ninguna',
  neverRun: 'Aún no se ejecutó en este worktree',
  lastPassed: when => `Última ejecución correcta · ${when}`,
  lastFailed: (code, when) => `Última ejecución fallida (salida ${code}) · ${when}`,
  skipped: count => (count === 1 ? '1 entrada ignorada: incumple una regla' : `${count} entradas ignoradas: incumplen una regla`),
  invalid: 'El archivo de comandos no es un JSON válido con una lista "commands".',
  tooLarge: 'El archivo de comandos es demasiado grande para leerlo.',
  missing: label => `«${label}» ya no está en el archivo de comandos del proyecto.`,
  exited: (label, code) => `${label} terminó con el código ${code}. Vuelve a ejecutarlo desde el menú del terminal.`
}

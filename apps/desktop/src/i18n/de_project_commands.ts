import type { ProjectCommandsCopy } from './types_project_commands'

export const deProjectCommands: ProjectCommandsCopy = {
  menu: 'Projektbefehle',
  heading: project => `Projektbefehle · ${project}`,
  review: 'Projektbefehle prüfen…',
  reviewChanged: 'Befehle geändert. Jetzt prüfen…',
  reviewTitle: 'Projektbefehle prüfen',
  reviewIntro: file =>
    `Diese Befehle stammen aus ${file}. Jeder läuft nur, wenn du ihn auswählst, in einem neuen Terminal-Tab auf diesem Gerät.`,
  reviewChangedIntro: file =>
    `${file} wurde geändert, seit du der Datei zuletzt vertraut hast. Prüfe jeden Befehl, bevor du dieser Version vertraust.`,
  trust: 'Diesen Befehlen vertrauen',
  folder: 'Ordner',
  environment: 'Umgebung',
  platforms: 'Plattformen',
  allPlatforms: 'Alle',
  none: 'Keine',
  neverRun: 'In diesem Worktree noch nicht ausgeführt',
  lastPassed: when => `Letzter Lauf erfolgreich · ${when}`,
  lastFailed: (code, when) => `Letzter Lauf fehlgeschlagen (Exit ${code}) · ${when}`,
  skipped: count => (count === 1 ? '1 Eintrag ignoriert: verstößt gegen eine Regel' : `${count} Einträge ignoriert: verstoßen gegen eine Regel`),
  invalid: 'Die Befehlsdatei ist kein gültiges JSON mit einer "commands"-Liste.',
  tooLarge: 'Die Befehlsdatei ist zu groß zum Lesen.',
  missing: label => `„${label}“ steht nicht mehr in der Befehlsdatei des Projekts.`,
  exited: (label, code) => `${label} wurde mit Code ${code} beendet. Starte ihn erneut über das Terminal-Menü.`
}

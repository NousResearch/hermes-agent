import type { UpdateWaitCopy } from './types_update_wait'

export const deUpdateWait: UpdateWaitCopy = {
  preflightHeading: count => (count === 1 ? '1 aktive Aufgabe läuft' : `${count} aktive Aufgaben laufen`),
  preflightBody:
    'Laufende Arbeit wird nie unterbrochen. Ein Update wartet vor dem Neustart, bis diese abgeschlossen sind.',
  windowsAppBody:
    'Hermes wird geschlossen, während diese Arbeit zu Ende läuft (höchstens 10 Minuten), dann aktualisiert und wieder geöffnet. Was danach noch läuft, wird beendet.',
  sourceAppBody:
    'Hermes wird geschlossen und wartet, bis diese Arbeit fertig ist (in der Regel höchstens 30 Minuten), wird dann aktualisiert und wieder geöffnet.',
  sourceStopNote:
    'Wenn du sie stattdessen stoppst, laufen abgebrochene Antworten in dieser App oder im Terminal nicht von selbst weiter: Sende deine Nachricht erneut.',
  sourceConfirmBody:
    'Das stoppt alles, was Hermes auf diesem Computer ausführt, auch was seit dem Erscheinen dieser Liste gestartet wurde.',
  preflightErrorHeading: 'Aktive Aufgaben konnten nicht geprüft werden',
  retryCheck: 'Erneut prüfen',
  updateWhenIdle: 'Aktualisieren, wenn im Leerlauf',
  waitingTitle: 'Wartet auf laufende Arbeit',
  waitingBody: 'Laufende Arbeit wird nie unterbrochen. Das Update läuft automatisch weiter, sobald sie fertig ist.',
  waitingCountdown: remaining => `Wartefenster: noch ${remaining}`,
  waitingForAnswer: 'Wartet auf Antwort',
  openChat: 'Chat öffnen',
  continueInBackground: 'Im Hintergrund fortsetzen',
  cancelUpdate: 'Update abbrechen',
  cancelling: 'Wird abgebrochen…',
  cancelUnavailable: 'Das Update wird bereits angewendet und kann nicht mehr abgebrochen werden.',
  forceAction: 'Arbeit stoppen & jetzt aktualisieren',
  forceConfirmTitle: 'Laufende Arbeit stoppen und jetzt aktualisieren?',
  forceConfirmBody: count =>
    count === 1
      ? 'Dadurch wird 1 laufende Aufgabe unterbrochen, damit das Backend sofort neu starten kann.'
      : `Dadurch werden ${count} laufende Aufgaben unterbrochen, damit das Backend sofort neu starten kann.`,
  forceConfirmAction: 'Stoppen & jetzt aktualisieren',
  forcing: 'Aktive Arbeit wird gestoppt…',
  keepWaiting: 'Weiter warten',
  pillHint: count => (count > 0 ? `wartet · ${count}` : 'wartet'),
  pillTooltip: count =>
    count === 1
      ? 'Backend-Update wartet auf 1 aktive Aufgabe — zum Anzeigen klicken'
      : `Backend-Update wartet auf ${count} aktive Aufgaben — zum Anzeigen klicken`,
  kindChat: 'Aktiver Chat',
  kindRoutine: 'Laufende Routine',
  kindSubagent: 'Subagent',
  kindProcess: 'Hintergrundbefehl',
  kindApi: 'API-Anfrage',
  kindDeferred: 'Arbeit aus einer früheren Antwort',
  kindMutation: 'Änderung an einem Chat',
  kindNotice: 'Subagent-Ergebnis zur Zustellung',
  kindBackgroundPrompt: 'Hintergrund-Prompt',
  kindSideQuestion: 'Nebenfrage',
  kindPreviewRestart: 'Vorschau-Neustart',
  kindWork: 'Aktive Aufgabe'
}

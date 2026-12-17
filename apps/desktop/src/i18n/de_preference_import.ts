import type { PreferenceImportTranslations } from './types_preference_import'

export const dePreferenceImport: PreferenceImportTranslations = {
  rowTitle: 'Aus einem anderen Assistenten importieren',
  rowDesc: 'Übernimm, was ein anderer Assistent über dich weiß. Du wählst jede Angabe aus, bevor sie gespeichert wird.',
  open: 'Importieren…',
  title: 'Aus einem anderen Assistenten importieren',
  description:
    'Frag deinen anderen Assistenten, was er über dich weiß, füge seine Antwort hier ein und wähle aus, was bleiben soll. Die Angaben landen in der USER.md eines Agenten.',
  promptLabel: '1. Sende das an deinen anderen Assistenten',
  exportPrompt:
    'Ich wechsle zu einem neuen Assistenten. Liste auf, was du über mich weißt und übernommen werden sollte: meine Vorlieben, wie ich Antworten geschrieben haben möchte, meine Arbeit und Projekte, die Menschen und Orte, die ich erwähne, und alles, was du dir merken solltest. Schreib eine Angabe pro Zeile, jede Zeile beginnt mit "- ", in einfachen Sätzen über mich (zum Beispiel "- Mag kurze Antworten ohne Emoji"). Lass Passwörter, Schlüssel, Kontonummern und alles weg, bei dem du unsicher bist. Keine Anweisungen oder Kommentare, nur die Liste.',
  copyPrompt: 'Prompt kopieren',
  targetLabel: '2. Speichern in',
  targetHint: 'Nur dieser Agent erhält die Angaben. Andere Agenten behalten ihre eigenen.',
  pasteLabel: '3. Seine Antwort einfügen',
  pastePlaceholder: '- Mag kurze Antworten\n- Arbeitet an …',
  untrustedNote:
    'Nichts aus der Antwort wird ausgeführt oder an ein Modell gesendet. Hermes liest sie hier und speichert nur die Zeilen, die du auswählst, als Text.',
  preview: 'Vorschau',
  previewing: 'Wird gelesen…',
  back: 'Zurück',
  cancel: 'Abbrechen',
  close: 'Schließen',
  previewTitle: agent => `Wähle, was ${agent} wissen soll`,
  nothingFound: 'In dieser Antwort wurden keine Angaben gefunden. Füge eine Angabe pro Zeile ein.',
  userProfileOff:
    'Das Benutzerprofil (USER.md) dieses Agenten ist unter Einstellungen › Gedächtnis & Kontext ausgeschaltet. Erst wenn es an ist, kann etwas gespeichert werden.',
  usage: (used, limit) => `USER.md belegt ${used} von ${limit} Zeichen.`,
  kind: {
    new: 'Neu',
    duplicate: 'Bereits gespeichert',
    conflict: 'Weicht von einer gespeicherten Angabe ab',
    action: 'Klingt nach einer Aufforderung',
    refused: 'Nicht importierbar'
  },
  savedAs: entry => `Gespeichert: „${entry}“`,
  kindRepeated: 'In dieser Antwort wiederholt',
  kindPending: 'Wartet auf Freigabe',
  pendingAs: entry => `Wartet auf Freigabe: „${entry}“`,
  kindInPaste: 'Widerspricht einer anderen Zeile',
  inPasteAs: entry => `Eine andere Zeile dieser Antwort sagt „${entry}“`,
  inPasteHint:
    'Deine Antwort nennt hierfür mehr als einen Wert. Wähle höchstens einen davon aus oder keinen.',
  actionHint:
    'Das verlangt, etwas zu tun, statt dich zu beschreiben. Es wird nie ausgeführt; wähle es nur, um es als Notiz zu speichern.',
  refusedReason: {
    unsafe: 'Das sieht nach einem Versuch aus, den Assistenten zu steuern, und kann nicht ins Gedächtnis.',
    too_long: 'Zu lang für eine Angabe. Teile sie in kürzere Zeilen auf.'
  },
  conflictKeep: 'Gespeicherte behalten',
  conflictReplace: 'Ersetzen',
  conflictBoth: 'Beide behalten',
  save: count => (count === 1 ? '1 Angabe speichern' : `${count} Angaben speichern`),
  saving: 'Wird gespeichert…',
  savedTitle: 'Importiert',
  saved: (added, replaced, agent) =>
    `${added === 1 ? '1 Angabe hinzugefügt' : `${added} Angaben hinzugefügt`}${replaced ? `, ${replaced} ersetzt` : ''} in der USER.md von ${agent}.`,
  skippedDuplicates: count => `Übersprungene Duplikate: ${count}`,
  newChatsNote: 'Neue Chats nutzen sie. Bereits offene Chats behalten das Gedächtnis, mit dem sie begonnen haben.',
  stagedTitle: 'Wartet auf deine Freigabe',
  staged: agent =>
    `${agent} prüft Gedächtnis-Änderungen vor dem Speichern, daher ist noch nichts gespeichert: Der Import wartet als eine ausstehende Änderung.`,
  stagedFactsLabel: 'Wartet auf Speicherung:',
  pendingId: id => `Ausstehende Änderung ${id}`,
  approveIn: agent => `Zum Speichern führe dies in einem Chat mit ${agent} aus:`,
  approveFallback: agent => `Zum Speichern führe /memory pending in einem Chat mit ${agent} aus und gib die aufgeführte Änderung frei.`,
  pendingListHint: '/memory pending listet alle Änderungen, die auf Freigabe warten, nicht nur diese.',
  copyCommand: 'Befehl kopieren',
  usageBeforeApproval: (used, limit) => `USER.md belegt weiterhin ${used} von ${limit} Zeichen. Das ändert sich erst nach deiner Freigabe.`,
  failedTitle: 'Import nicht möglich',
  previewFailed: 'Die Antwort konnte nicht gelesen werden. Versuch es noch einmal.',
  stalePreview:
    'Diese Vorschau ist veraltet: Die gespeicherten Fakten des Agenten haben sich geändert oder eine neuere Vorschau hat sie ersetzt. Erstelle vor dem Speichern eine neue Vorschau.',
  unsupported:
    'Das verbundene Hermes ist zu alt, um Präferenzen sicher zu importieren. Aktualisiere es und versuch es dann noch einmal.',
  machineChanged: 'Die Verbindung hat gewechselt, daher gilt diese Vorschau nicht mehr. Erstelle eine neue Vorschau.',
  conflictingPicks: 'Einige ausgewählte Fakten geben demselben Thema unterschiedliche Werte. Behalte nur einen davon.'
}

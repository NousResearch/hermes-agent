import type { ImagePinsCopy } from './types_image_pins'

export const deImagePins: ImagePinsCopy = {
  markCorrections: 'Korrekturen markieren',
  stopMarking: 'Korrekturen markieren beenden',
  addPinAtCenter: 'Markierung in der Mitte hinzufügen',
  pinLabel: number => `Markierung ${number}`,
  pinNoteLabel: number => `Korrektur für Markierung ${number}`,
  pinNotePlaceholder: 'Beschreibe die Änderung an dieser Stelle…',
  removePin: number => `Markierung ${number} entfernen`,
  placeHint:
    'Klicke auf das Bild, um eine Markierung zu setzen. Pfeiltasten verschieben die ausgewählte Markierung, Entf entfernt sie.',
  hashing: 'Bild wird gelesen…',
  hashFailed: 'Dieses Bild konnte nicht gelesen werden, daher lassen sich keine Markierungen setzen.',
  invalidated: 'Das Bild hat sich geändert, daher wurden die bisherigen Markierungen entfernt.',
  approximate:
    'Änderungen sind ungefähr: Das Modell zeichnet das Bild neu, daher können sich auch Bereiche nahe oder außerhalb deiner Markierungen ändern.',
  checkingSupport: 'Unterstützung für Bildbearbeitung wird geprüft…',
  noBackend: 'Das Senden markierter Korrekturen ist in dieser Hermes-Version noch nicht verfügbar.',
  recipientUnsupported: 'Das Ziel für dieses Bild lässt sich nicht bestätigen. Prüfe die Endpunkt-URL des Bildanbieters.',
  providerCannotEdit: provider =>
    `${provider} kann keine Bilder bearbeiten. Wechsle zu einem Anbieter mit Bildbearbeitung, um Markierungen zu senden.`,
  supportError: 'Es konnte nicht geprüft werden, ob Bildbearbeitung verfügbar ist.',
  needNote: 'Schreibe für mindestens eine Markierung eine Korrektur.',
  send: count => (count === 1 ? '1 Korrektur senden' : `${count} Korrekturen senden`),
  confirmTitle: (count, provider, model) =>
    count === 1
      ? `1 Korrektur an ${provider} (${model}) senden?`
      : `${count} Korrekturen an ${provider} (${model}) senden?`,
  confirmSend: 'Senden',
  cancel: 'Abbrechen',
  sending: 'Wird gesendet…',
  sent: 'Korrekturen gesendet.',
  sendFailed: message => `Korrekturen konnten nicht gesendet werden: ${message}`,
  sourceNotLocal: 'Mit Markierungen lassen sich nur von Hermes gespeicherte Bilddateien bearbeiten.',
  noProfile:
    'Es ließ sich nicht ermitteln, zu welchem Agenten dieser Chat gehört, daher kann die Bearbeitung nicht zugestellt werden.',
  providerMissing: provider => `Das Bild-Backend ${provider} ist konfiguriert, aber nicht installiert.`,
  sourceChanged:
    'Die Bilddatei hat sich seit dem Setzen der Markierungen geändert, daher wurden sie entfernt. Setze sie erneut.',
  staleTarget: 'Das Bild-Backend hat sich geändert. Prüfe das neue und bestätige erneut.',
  resultReady: 'Bearbeitetes Bild',
  saveResult: 'Bearbeitetes Bild speichern',
  pinLimit: (max: number) => `Bis zu ${max} Markierungen pro Bearbeitung.`,
  noteLimit: (max: number) => `Notizen sind auf ${max} Zeichen begrenzt.`,
  toolLabel: 'Bearbeitungswerkzeug',
  toolPins: 'Pins',
  toolBrush: 'Bereich entfernen',
  brushHint: 'Übermale, was entfernt werden soll. Radieren verkleinert den bemalten Bereich.',
  brushPaint: 'Malen',
  brushErase: 'Radieren',
  brushUndo: 'Rückgängig',
  brushRedo: 'Wiederholen',
  brushRemove: 'Entfernen',
  brushConfirm: (provider, model) => `Bemalten Bereich mit ${provider} (${model}) entfernen?`,
  brushReadFailed: 'Dieses Bild konnte nicht gelesen werden, daher ist der Entfernen-Pinsel nicht verfügbar.',
  brushTooLarge: megapixels => `Dieses Bild ist zu groß zum Entfernen (Limit ${megapixels} MP).`,
  brushEmpty: 'Übermale zuerst den Bereich, der entfernt werden soll.',
  brushOriginalKept:
    'Das Modell erhält das ganze Bild und die Maske. Auch unmarkierte Bereiche können sich ändern. Das Original bleibt erhalten.',
  brushSent: 'Bearbeitung fertig. Prüfe das Ergebnis.',
  brushSourceChanged:
    'Die Bilddatei hat sich seit dem Malen geändert, daher wurden die Pinselstriche gelöscht. Male erneut.'
}

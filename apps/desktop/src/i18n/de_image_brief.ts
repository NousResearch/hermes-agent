import type { ImageBriefCopy } from './types_image_brief'

export const deImageBrief: ImageBriefCopy = {
  menuItem: 'Bild-Briefing…',
  title: 'Bild-Briefing',
  description:
    'Ein Entwurf, wie das nächste Bild aussehen soll. Hier wird nichts erzeugt: Bitte im Chat um das Bild, wenn du so weit bist.',
  shapeLabel: 'Format',
  shapeNames: { landscape: 'Querformat', square: 'Quadratisch', portrait: 'Hochformat' },
  shapeUnset: 'Nicht gesetzt',
  textLabel: 'Exakt zu übernehmender Text',
  textPlaceholder: 'z. B. SOMMERSCHLUSSVERKAUF',
  textHint: 'Nur in diesem Entwurf gespeichert: Erwähne ihn im Chat, wenn das Bild ihn braucht.',
  referenceLabel: 'Referenzbild',
  referencePlaceholder: 'Pfad oder URL',
  optional: '(optional)',
  starterLabel: 'Vorlage',
  starterNone: 'Keine',
  starterNames: {
    poster: 'Poster',
    'social-post': 'Social-Media-Post',
    infographic: 'Infografik',
    'product-shot': 'Produktfoto',
    banner: 'Banner'
  },
  backendLabel: 'Aktives Bild-Backend',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: 'Kein Bild-Backend konfiguriert',
  backendShapes: shapes => `Rendert: ${shapes}`,
  providerSize: 'Größe des Anbieters',
  converted: (intent, shape, size) =>
    `Dieses Backend kann kein Format „${intent}“ rendern: Es verwendet ${shape} (${size}).`,
  statusDraft: 'Entwurf, nicht bestätigt',
  statusConfirmed: 'Für dieses Backend bestätigt',
  statusNeedsReconfirm: 'Backend seit der Bestätigung geändert',
  statusEdited: 'Seit der Bestätigung bearbeitet: vor dem nächsten Bild erneut bestätigen',
  changedTarget: (pinned, active) =>
    `Bestätigt für ${pinned}. Das aktive Backend ist jetzt ${active}. Die Bilderzeugung pausiert, bis du das neue Ziel bestätigst oder das Briefing löschst.`,
  unsavedHint: 'Speichere deine Änderungen vor dem Bestätigen.',
  save: 'Entwurf speichern',
  confirm: 'Ziel bestätigen',
  confirmChanged: 'Neues Ziel bestätigen',
  clear: 'Briefing löschen',
  working: 'Wird ausgeführt…',
  loadFailed: 'Das Bild-Briefing konnte von diesem Backend nicht geladen werden.',
  draftOnly:
    'Text, Referenz und Vorlage sind nur Entwurfsnotizen: Sie werden weder an das Modell noch an das Bild-Backend gesendet. Beim Bestätigen werden nur Backend, Format und Größe unten festgelegt.',
  resolved: (shape, size) => `Wird gerendert als: ${shape} (${size})`,
  resolvedUnset: (shape, size) => `Kein Format gesetzt: wird als ${shape} (${size}) gerendert`,
  resolvedDefault: 'Wird im Standardformat und in der Standardgröße des Backends gerendert',
  staleWarning:
    'Das Briefing oder das Bild-Backend hat sich geändert, bevor deine Bestätigung ankam. Es wurde nichts bestätigt: Prüfe die aktualisierten Angaben und bestätige dann erneut.',
  unreadable:
    'Das gespeicherte Bild-Briefing ist beschädigt und kann nicht gelesen werden. Lösche es, um neu zu beginnen.',
  clearConfirm: 'Gespeichertes Bild-Briefing löschen? Das kann nicht rückgängig gemacht werden.',
  clearUnreadableConfirm:
    'Beschädigtes Bild-Briefing löschen? Sein Inhalt lässt sich nicht wiederherstellen, und das kann nicht rückgängig gemacht werden.'
}

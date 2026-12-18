import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const deRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: 'Bereitgestellte Quellen',
  hint: 'Dem Modell für diese Antwort gegeben; kein Beweis, dass es sie genutzt hat. Nur du siehst das.',
  supplied: count => `${count} bereitgestellt`,
  opaque: (count, provider) => `${count} weitere von ${provider} (nur Anzahl)`,
  opaqueAny: count => `${count} weitere (nur Anzahl)`,
  open: 'Öffnen',
  opening: 'Wird geöffnet…',
  unavailable: 'Nicht mehr verfügbar: gelöscht oder für dich nicht mehr lesbar.',
  failed: 'Diese Quelle konnte nicht geöffnet werden',
  undated: 'Datum unbekannt'
}

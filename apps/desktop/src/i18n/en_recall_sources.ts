import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const enRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: 'Sources supplied',
  hint: 'Given to the model for this reply; not proof it used them. Only you can see this.',
  supplied: count => `${count} supplied`,
  opaque: (count, provider) => `${count} more from ${provider} (count only)`,
  opaqueAny: count => `${count} more (count only)`,
  open: 'Open',
  opening: 'Opening…',
  unavailable: 'No longer available: deleted, or you can no longer open it.',
  failed: 'Could not open this source',
  undated: 'date unknown'
}

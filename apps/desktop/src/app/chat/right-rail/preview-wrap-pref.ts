import { Codecs, persistentAtom } from '@/lib/persisted'

// Whether the rendered file preview soft-wraps long lines (fenced code blocks)
// instead of scrolling them inside their box. Global renderer presentation
// preference, scope declared in the key; sticks across files and sessions.
// Source view keeps choosing by language (`wrapsLongLines`); this only governs
// the rendered mode.
export const $previewWrapLongLines = persistentAtom(
  'hermes.desktop.previewWrapLongLines',
  false,
  Codecs.bool
)

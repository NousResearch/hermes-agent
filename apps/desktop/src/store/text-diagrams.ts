import { Codecs, persistentAtom } from '@/lib/persisted'

export const $expandTextDiagrams = persistentAtom('hermes.desktop.expandTextDiagrams', false, Codecs.bool)

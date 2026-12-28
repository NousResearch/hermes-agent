import { type Codec, persistentAtom } from '@/lib/persisted'

export type CodeBlockCollapse = 'compact' | 'off' | 'tall'

const STORAGE_KEY = 'hermes.desktop.codeBlockCollapse'

const collapseCodec: Codec<CodeBlockCollapse> = {
  decode: raw => (raw === 'tall' || raw === 'off' ? raw : 'compact'),
  encode: value => value
}

export const $codeBlockCollapse = persistentAtom<CodeBlockCollapse>(STORAGE_KEY, 'compact', collapseCodec)

export function setCodeBlockCollapse(mode: CodeBlockCollapse) {
  $codeBlockCollapse.set(mode)
}

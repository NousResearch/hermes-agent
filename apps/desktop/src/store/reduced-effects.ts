import { Codecs, persistentAtom } from '@/lib/persisted'

export const $reducedEffects = persistentAtom('hermes.desktop.reducedEffects.v1', false, Codecs.bool)

export function setReducedEffects(enabled: boolean): void {
  $reducedEffects.set(enabled)
}

export function reducesEffects(doc: Document): boolean {
  return doc.documentElement.hasAttribute('data-reduced-effects')
}

if (typeof document !== 'undefined') {
  $reducedEffects.subscribe(enabled => document.documentElement.toggleAttribute('data-reduced-effects', enabled))
}

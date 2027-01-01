import { Codecs, persistentAtom } from '@/lib/persisted'

const KEY = 'hermes.desktop.model-pricing.v1'

/** Whether the model picker shows per-model token prices. Off by default: most rows are noise until you're comparing cost. */
export const $showModelPricing = persistentAtom(KEY, false, Codecs.bool, { follow: true })

export function setShowModelPricing(on: boolean) {
  $showModelPricing.set(on)
}

import { atom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'

// Read-aloud volume, 0..1, on this computer. The banner slider and the Speech
// settings page set the same value; the output layer applies it to every clip.
const VOLUME_KEY = 'hermes.desktop.readAloudVolume'

const clampVolume = (value: number): number => (Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 1)

function storedVolume(): number {
  const raw = storedString(VOLUME_KEY)

  return raw === null ? 1 : clampVolume(Number(raw))
}

export const $readAloudVolume = atom<number>(storedVolume())

export function setReadAloudVolume(value: number) {
  const volume = clampVolume(value)

  $readAloudVolume.set(volume)
  persistString(VOLUME_KEY, String(volume))
}

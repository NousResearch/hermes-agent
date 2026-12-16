import { atom } from 'nanostores'

// One composer in this window holds voice input at a time: the last to start wins (#170929).
export const $voiceOwner = atom<null | { conversation: boolean; token: symbol }>(null)

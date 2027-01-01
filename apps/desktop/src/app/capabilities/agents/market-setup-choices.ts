import { storedStringRecord, writeJson } from '@/lib/storage'

export function saveMarketSkip(storage: string, identity: string, state: string | null) {
  const saved = storedStringRecord(storage)
  if (state !== null) {
    saved[identity] = state
  } else if (Object.hasOwn(saved, identity)) {
    delete saved[identity]
  } else {
    return
  }
  writeJson(storage, Object.keys(saved).length ? saved : null)
}

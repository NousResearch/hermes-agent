import { atom } from 'nanostores'

// A pinned tab and another session's document can share a URL. A tab keeps
// its id across renames. Standalone previews without an id still use the URL.
const $dirtyPreviews = atom<Record<string, true>>({})

export function isPreviewDirty(tabId: string, url: string): boolean {
  const dirty = $dirtyPreviews.get()

  return Boolean(dirty[tabId] || dirty[url])
}

export function setPreviewDirty(key: string, dirty: boolean): void {
  if (!key) {
    return
  }

  const current = $dirtyPreviews.get()
  const has = Boolean(current[key])

  if (dirty === has) {
    return
  }

  if (dirty) {
    $dirtyPreviews.set({ ...current, [key]: true })

    return
  }

  const next = { ...current }
  delete next[key]
  $dirtyPreviews.set(next)
}

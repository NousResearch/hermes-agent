import { atom } from 'nanostores'

// URLs of preview targets that have unsaved spot-editor changes, keyed by
// `target.url` so the rail can render a VS Code-style "modified" dot on the tab
// without threading editor state up through the pane. The editor in
// `preview-file.tsx` is the sole writer; the rail tabs are the readers.
export const $dirtyPreviewUrls = atom<Record<string, true>>({})

// The editors holding unsaved text, per url: a file can be open in two tabs, and
// a clean one must not clear the other's state.
const dirtyEditors = new Map<string, Set<unknown>>()

export function setPreviewDirty(url: string, unsaved: boolean, editor?: unknown): void {
  if (!url) {
    return
  }

  const editors = dirtyEditors.get(url) ?? new Set()
  dirtyEditors.set(url, editors)
  editors[unsaved ? 'add' : 'delete'](editor)

  if (editors.size === 0) {
    dirtyEditors.delete(url)
  }

  const dirty = editors.size > 0
  const current = $dirtyPreviewUrls.get()
  const has = Boolean(current[url])

  if (dirty === has) {
    return
  }

  if (dirty) {
    $dirtyPreviewUrls.set({ ...current, [url]: true })

    return
  }

  const next = { ...current }
  delete next[url]
  $dirtyPreviewUrls.set(next)
}

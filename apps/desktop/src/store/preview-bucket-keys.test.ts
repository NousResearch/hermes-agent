// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import {
  $previewTabs,
  findPreviewTabTokensForRename,
  openPreview,
  type PreviewTarget,
  retargetPreviewTabsForRename,
  setPreviewScope
} from './preview'

const TABS_STORAGE_KEY = 'hermes.desktop.previewTabs.v2'

function fileTarget(source: string): PreviewTarget {
  return { kind: 'file', label: source, path: source, previewKind: 'text', source, url: `file://${source}` }
}

function storedBuckets(): Record<string, { target: { path?: string } }[]> {
  const raw = window.localStorage.getItem(TABS_STORAGE_KEY)

  return raw ? JSON.parse(raw) : {}
}

// Profile keys come from gateway/session data and index the per-profile tab
// buckets (CodeQL #2443). A key that names an Object.prototype member must be
// an ordinary bucket, never a prototype write that drops the profile's tabs.
describe('preview tab buckets keyed by profile name', () => {
  afterEach(() => {
    setPreviewScope('default')
    window.localStorage.clear()
  })

  it.each(['work', '__proto__', 'constructor'])(
    'keeps and retargets tabs of a background profile named %s',
    profile => {
      setPreviewScope(profile)
      openPreview(fileTarget('/w/old.txt'))
      const allowedTabTokens = findPreviewTabTokensForRename('/w/old.txt', { profile })
      setPreviewScope('default')

      retargetPreviewTabsForRename('/w/old.txt', '/w/new.txt', { allowedTabTokens, profile })

      expect(Object.hasOwn(storedBuckets(), profile)).toBe(true)
      expect(storedBuckets()[profile].map(tab => tab.target.path)).toEqual(['/w/new.txt'])

      setPreviewScope(profile)
      expect($previewTabs.get().map(tab => tab.target.kind === 'file' && tab.target.path)).toEqual(['/w/new.txt'])
    }
  )
})

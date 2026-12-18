// @vitest-environment jsdom
// #171876: an explainer pinned in chat A, then chat B opening a source with the
// same path, used to reuse A's pinned tab — B's open overwrote the pin's
// source, B's card read A's pin as "open", and its toggle closed A's pin.
// A file tab's identity is (owner session, path): a pin keeps the owner and
// source it was opened with, and a source-scoped close only touches its owner.
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import {
  $previewTabs,
  closePreviewForSource,
  closeRightRail,
  openPreview,
  previewSourceOpenFor,
  type PreviewTarget,
  setPreviewTabPinned
} from './preview'
import { $selectedStoredSessionId } from './session'

function fileTarget(path: string, source: string): PreviewTarget {
  return { kind: 'file', label: source, path, previewKind: 'html', source, url: `file://${path}` }
}

const SAME_PATH = '/work/shared/report.html'

function pinAFromChatA(): string {
  $selectedStoredSessionId.set('sess-a')
  openPreview(fileTarget(SAME_PATH, 'a-src/report.html'), 'sess-a')
  const id = $previewTabs.get()[0]!.id
  setPreviewTabPinned(id, true)

  return id
}

describe('pinned preview file identity is per owner session', () => {
  beforeEach(() => {
    $selectedStoredSessionId.set(null)
    closeRightRail()
    window.localStorage.clear()
  })

  afterEach(() => {
    $selectedStoredSessionId.set(null)
    closeRightRail()
    window.localStorage.clear()
  })

  it("opens B's same-path source in B's own tab and leaves A's pin untouched", () => {
    const pinned = pinAFromChatA()

    $selectedStoredSessionId.set('sess-b')
    openPreview(fileTarget(SAME_PATH, 'b-src/report.html'), 'sess-b')

    const tabs = $previewTabs.get()
    const aPin = tabs.find(tab => tab.id === pinned)

    expect(aPin).toMatchObject({ pinned: true, sessionId: 'sess-a' })
    expect(aPin?.target.source).toBe('a-src/report.html')
    expect(tabs.filter(tab => tab.id !== pinned)).toMatchObject([
      { pinned: false, sessionId: 'sess-b', target: { source: 'b-src/report.html' } }
    ])

    // Re-opening from B re-fronts B's tab instead of minting another.
    openPreview(fileTarget(SAME_PATH, 'b-src/report.html'), 'sess-b')
    expect($previewTabs.get()).toHaveLength(2)
  })

  it('reports and closes a source only for the owner that asked', () => {
    const pinned = pinAFromChatA()

    $selectedStoredSessionId.set('sess-b')
    expect(previewSourceOpenFor('a-src/report.html', 'sess-b')).toBe(false)
    expect(previewSourceOpenFor('a-src/report.html', 'sess-a')).toBe(true)

    // B has nothing of its own showing this source: A's pin must survive.
    expect(closePreviewForSource('a-src/report.html', 'sess-b')).toBe(false)
    expect($previewTabs.get().map(tab => tab.id)).toEqual([pinned])

    openPreview(fileTarget(SAME_PATH, 'b-src/report.html'), 'sess-b')
    expect(previewSourceOpenFor('b-src/report.html', 'sess-b')).toBe(true)
    expect(closePreviewForSource('b-src/report.html', 'sess-b')).toBe(true)
    expect($previewTabs.get().map(tab => tab.id)).toEqual([pinned])

    // The pin's own chat still closes it.
    $selectedStoredSessionId.set('sess-a')
    expect(closePreviewForSource('a-src/report.html', 'sess-a')).toBe(true)
    expect($previewTabs.get()).toEqual([])
  })
})

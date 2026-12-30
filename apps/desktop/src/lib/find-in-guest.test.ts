// @vitest-environment jsdom
/** ⌘F with a Browser page focused searches that page, never the chat (#159225). */
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $findInPage, closeFindBar, findNext, findPrevious, openFindBar, setFindQuery } from '@/store/find-in-page'

let request = 0
const findInPage = vi.fn((_text: string, _options: { findNext: boolean; forward: boolean }) => ++request)
const stopFindInPage = vi.fn()

function plant() {
  document.body.innerHTML = '<div data-chat-surface=""><p>needle</p><textarea></textarea></div>'
  const webview = Object.assign(document.createElement('webview'), { findInPage, stopFindInPage })
  webview.tabIndex = 0
  document.body.append(webview)

  return { composer: document.querySelector('textarea')!, webview }
}

function found(webview: HTMLElement, requestId: number, activeMatchOrdinal: number, matches: number) {
  webview.dispatchEvent(
    Object.assign(new Event('found-in-page'), {
      result: { activeMatchOrdinal, finalUpdate: true, matches, requestId }
    })
  )
}

const counter = () => [$findInPage.get().matchOrdinal, $findInPage.get().matchCount]
const chatHits = () => document.querySelectorAll('mark.find-hit').length

beforeEach(() => {
  request = 0
  vi.clearAllMocks()
})

afterEach(() => {
  closeFindBar()
  document.body.innerHTML = ''
})

it('searches only the focused page, steps in it, and hands focus back', async () => {
  const { webview } = plant()
  webview.focus()
  openFindBar()
  await setFindQuery('needle')
  found(webview, 1, 1, 3)

  expect(findInPage).toHaveBeenLastCalledWith('needle', { findNext: true, forward: true })
  expect([counter(), chatHits()]).toEqual([[1, 3], 0])

  findNext()
  findPrevious()
  // A late answer to an older request must not win.
  found(webview, 2, 2, 3)
  expect(counter()).toEqual([1, 3])
  expect(findInPage.mock.calls.slice(1).map(call => call[1])).toEqual([
    { findNext: false, forward: true },
    { findNext: false, forward: false }
  ])

  webview.blur()
  closeFindBar()
  expect(stopFindInPage).toHaveBeenCalledOnce()
  expect(document.activeElement).toBe(webview)
})

it('moves between the page and the chat when ⌘F repeats, and ends with the page', async () => {
  const { composer, webview } = plant()
  webview.focus()
  openFindBar()
  await setFindQuery('needle')
  found(webview, 1, 1, 3)

  composer.focus()
  openFindBar()
  expect([counter(), chatHits()]).toEqual([[1, 1], 1])

  webview.focus()
  openFindBar()
  found(webview, 2, 1, 3)
  expect([counter(), chatHits()]).toEqual([[1, 3], 0])

  webview.dispatchEvent(new Event('did-navigate'))
  expect($findInPage.get().active).toBe(false)
})

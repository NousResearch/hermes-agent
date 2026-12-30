// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { noteAgentTouch, noteTabOpened, noteUserOpen, noteUserTouch } from '@/lib/preview-touch'

import { watchVisitedPages } from './preview-visits'

const urls = () =>
  (JSON.parse(localStorage.getItem('hermes.desktop.browserRecents.work') ?? '[]') as { title: string; url: string }[]).map(
    page => `${page.url} ${page.title}`.trim()
  )

const guest = (type: string, detail: object) => Object.assign(new Event(type), detail)

describe('watchVisitedPages', () => {
  let webview: HTMLElement
  const land = (url: string, extra = {}) => webview.dispatchEvent(guest('did-navigate', { url, ...extra }))

  beforeEach(() => {
    localStorage.clear()
    webview = document.createElement('div')
    watchVisitedPages(webview, 'tab', () => 'work')
  })

  it('keeps pages the user opened, with their title, and not error answers', () => {
    noteUserTouch('tab')
    land('https://a.test/')
    webview.dispatchEvent(guest('page-title-updated', { title: 'Alpha' }))
    land('https://a.test/gone', { httpResponseCode: 404 })
    webview.dispatchEvent(guest('page-title-updated', { title: 'Not found' }))

    expect(urls()).toEqual(['https://a.test/ Alpha'])
  })

  it('leaves out what the agent opened or clicked, until the user moves on in it', () => {
    noteTabOpened('tab', 'https://agent.test/')
    land('https://agent.test/')
    noteAgentTouch('tab')
    // The agent's own click, reported by the page.
    webview.dispatchEvent(guest('ipc-message', { channel: 'preview-user-input' }))
    land('https://agent.test/two')
    expect(urls()).toEqual([])

    noteTabOpened('tab', 'https://agent.test/three')
    land('https://agent.test/three')
    noteUserTouch('tab')
    land('https://agent.test/four')
    expect(urls()).toEqual(['https://agent.test/four'])
  })

  it('keeps a link the user opened from the app', () => {
    noteUserOpen('https://link.test/')
    noteTabOpened('tab', 'https://link.test/')
    land('https://link.test/')

    expect(urls()).toEqual(['https://link.test/'])
  })
})

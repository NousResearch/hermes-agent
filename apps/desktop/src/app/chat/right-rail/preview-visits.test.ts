// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { originalPageUrl, rememberForward } from '@/lib/preview-origin'
import { noteAgentTouch, noteTabOpened, noteUserOpen, noteUserTouch, userTouchedLast } from '@/lib/preview-touch'

import { watchVisitedPages } from './preview-visits'

const urls = () =>
  (
    JSON.parse(localStorage.getItem('hermes.desktop.browserRecents.work') ?? '[]') as { title: string; url: string }[]
  ).map(page => `${page.url} ${page.title}`.trim())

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

  it('does not keep an error answer whose anchor the user clicks', () => {
    noteUserTouch('tab')
    land('https://a.test/gone', { httpResponseCode: 404 })
    webview.dispatchEvent(guest('did-navigate-in-page', { url: 'https://a.test/gone#top' }))

    expect(urls()).toEqual([])
  })

  it('keeps the page the agent had opened once the user opens it too', () => {
    noteTabOpened('tab', 'https://a.test/')
    land('https://a.test/')
    noteUserTouch('tab')
    land('https://a.test/')

    expect(urls()).toEqual(['https://a.test/'])
  })

  // The live address is a temporary port; only the remote one can be opened again.
  it.each([
    ['http://localhost:3000/notes', 'http://127.0.0.1:39177/notes', 'http://localhost:3000/notes'],
    ['http://localhost:3000/', 'http://127.0.0.1:39177/list?page=2#/a', 'http://localhost:3000/list?page=2#/a'],
    ['https://127.0.0.1:8443/', 'http://127.0.0.1:39178/x', 'https://127.0.0.1:8443/x'],
    ['http://localhost:3000/', 'http://127.0.0.1:39179/reset?t=x7Kp2QmR9d', null],
    ['http://localhost:3000/', 'http://127.0.0.1:40000/other', 'http://127.0.0.1:40000/other']
  ])('asked for %s, landed on %s: keeps %s', (asked, live, kept) => {
    rememberForward(asked, live.includes(':40000') ? 'http://127.0.0.1:39177/' : live)
    noteUserTouch('tab')
    land(live)

    expect(urls()).toEqual(kept ? [kept] : [])
    expect(originalPageUrl('https://example.com/a?b=c#d')).toBe('https://example.com/a?b=c#d')
  })

  it('keeps a link the user opened from the app', () => {
    noteUserOpen('https://link.test/')
    noteTabOpened('tab', 'https://link.test/')
    land('https://link.test/')

    expect(urls()).toEqual(['https://link.test/'])
  })

  it('keeps it for that tab when its pane mounts twice, and not for the agent’s tab', () => {
    noteUserOpen('https://twice.test/')
    noteTabOpened('tab', 'https://twice.test/')
    noteTabOpened('tab', 'https://twice.test/')
    expect(userTouchedLast('tab')).toBe(true)

    noteTabOpened('agent-tab', 'https://twice.test/')
    expect(userTouchedLast('agent-tab')).toBe(false)
  })
})

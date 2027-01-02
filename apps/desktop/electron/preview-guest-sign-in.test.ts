import { EventEmitter } from 'node:events'

import type { WebContents } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { notePreviewGuestHidden } from './preview-guest-offscreen'
import { answerPreviewSignIn, type PreviewSignInEvent, watchPreviewGuestSignIn } from './preview-guest-sign-in'

const SITE = 'http://router.test'
let nextGuestId = 100

function openTab(page = `${SITE}/`) {
  let sent!: (details: unknown) => void
  const owner = { isDestroyed: () => false, send: vi.fn() }

  const guest = Object.assign(new EventEmitter(), {
    getType: () => 'webview',
    getURL: () => page,
    hostWebContents: owner,
    id: ++nextGuestId,
    isDestroyed: () => false,
    isLoadingMainFrame: () => false,
    mainFrame: { url: page },
    session: { webRequest: { onSendHeaders: (_filter: unknown, listener: typeof sent) => (sent = listener) } }
  }) as unknown as EventEmitter & WebContents

  watchPreviewGuestSignIn(guest)

  /** One request that the server answers with 401; returns Electron's callback. */
  const challenge = (url: string, { frame = SITE, isProxy = false, realm = 'admin', type = 'mainFrame' } = {}) => {
    const preventDefault = vi.fn()
    const callback = vi.fn()
    const asking = { origin: frame, parent: { origin: frame } }
    sent({ frame: asking, resourceType: type, url, webContents: guest })
    guest.emit(
      'login',
      { preventDefault },
      { isRequestForNavigation: /Frame$/.test(type), url },
      { isProxy, realm },
      callback
    )

    return { callback, held: preventDefault.mock.calls.length === 1 }
  }

  const shown = () => (owner.send.mock.lastCall?.[1] as PreviewSignInEvent | undefined)?.request ?? null
  const sender = owner as unknown as WebContents

  /** The next page is on screen. */
  const arrive = (url: string) => {
    Object.assign(guest.mainFrame, { url })
    guest.emit('did-navigate')
  }

  const leave = () => guest.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })

  return { arrive, challenge, guest, leave, sender, shown }
}

describe('watchPreviewGuestSignIn', () => {
  it('asks for a protected page, asks again after a wrong password, and passes the answer on', () => {
    const { challenge, guest, sender, shown } = openTab('about:blank')
    const first = challenge(`${SITE}/admin?x=1#top`)

    expect(first.held).toBe(true)
    expect(shown()).toMatchObject({ address: `${SITE}/admin?x=1`, origin: SITE, retry: false })

    answerPreviewSignIn(sender, guest, shown()!.id, { password: 'wrong', username: 'me' })
    expect(first.callback).toHaveBeenCalledExactlyOnceWith('me', 'wrong')

    const second = challenge(`${SITE}/admin?x=1`)
    expect(shown()).toMatchObject({ retry: true })

    answerPreviewSignIn(sender, guest, shown()!.id, null)
    expect(second.callback).toHaveBeenCalledExactlyOnceWith()

    // The 401 page's own protected pictures do not ask what the user just declined.
    expect(challenge(`${SITE}/logo.png`, { type: 'image' }).held).toBe(false)
  })

  it('names the next site of a redirect, without blaming the password the first one accepted', () => {
    const { challenge, guest, sender, shown } = openTab()
    challenge(`${SITE}/jump`)
    expect(shown()).toMatchObject({ coversPage: false, origin: SITE })
    answerPreviewSignIn(sender, guest, shown()!.id, { password: 'p', username: 'u' })

    challenge('http://next.test/end')
    expect(shown()).toMatchObject({
      address: 'http://next.test/end',
      coversPage: true,
      origin: 'http://next.test',
      retry: false
    })

    // Another area of the site that just refused a password has refused nothing yet.
    answerPreviewSignIn(sender, guest, shown()!.id, { password: 'wrong', username: 'u' })
    challenge('http://next.test/logs', { realm: 'logs' })
    expect(shown()).toMatchObject({ retry: false })
  })

  it('keeps the asking address up until the page behind the password arrives', () => {
    const { challenge, guest, sender, shown } = openTab()
    challenge('http://next.test/')
    answerPreviewSignIn(sender, guest, shown()!.id, { password: 'p', username: 'u' })
    expect(shown()).not.toBeNull()

    guest.emit('did-navigate')
    expect(shown()).toBeNull()
  })

  it('hides the page on screen when another site asks, even if getURL() already names that site', () => {
    const { challenge, guest, shown } = openTab()
    guest.getURL = () => 'http://next.test/secret'
    challenge('http://next.test/secret')

    expect(shown()).toMatchObject({ address: 'http://next.test/secret', coversPage: true })
  })

  it('takes a prompt of the page the user left away with it, and the no it got', () => {
    const { arrive, challenge, guest, leave, sender, shown } = openTab()
    leave()
    const late = challenge(`${SITE}/poll`, { type: 'xhr' })
    expect(shown()).not.toBeNull()
    arrive('http://next.test/')
    expect(late.callback).toHaveBeenCalledExactlyOnceWith()
    expect(shown()).toBeNull()

    leave()
    challenge('http://next.test/poll', { frame: 'http://next.test', type: 'xhr' })
    answerPreviewSignIn(sender, guest, shown()!.id, null)
    arrive(`${SITE}/`)
    expect(challenge(`${SITE}/api`, { type: 'xhr' }).held).toBe(true)
  })

  it('ignores a late challenge for an address the user already replaced', () => {
    const { challenge, guest, leave, shown } = openTab()
    challenge('http://slow.test/')
    leave()

    // Its server answers now, before the new page's own request has left.
    const preventDefault = vi.fn()
    const details = { isRequestForNavigation: true, url: 'http://slow.test/' }
    guest.emit('login', { preventDefault }, details, { isProxy: false, realm: 'admin' }, vi.fn())

    expect(preventDefault).not.toHaveBeenCalled()
    expect(shown()).toBeNull()
  })

  it.each(['render-process-gone', 'destroyed'])('uncovers the tab on %s while a sent password is on its way', event => {
    const { challenge, guest, sender, shown } = openTab()
    challenge('http://next.test/')
    answerPreviewSignIn(sender, guest, shown()!.id, { password: 'p', username: 'u' })
    expect(shown()).not.toBeNull()

    guest.emit(event)
    expect(shown()).toBeNull()
  })

  it.each([
    ['an image from another site', 'http://other.test/x.png', { type: 'image' }],
    ["another site's frame", 'http://other.test/frame', { type: 'subFrame' }],
    [
      "the page's own address, asked for by another site's frame",
      `${SITE}/x`,
      { frame: 'http://other.test', type: 'xhr' }
    ],
    ['a proxy', `${SITE}/`, { isProxy: true }]
  ])('leaves a challenge from %s unanswered', (_name, url, options) => {
    const { challenge, shown } = openTab()

    expect(challenge(url, options).held).toBe(false)
    expect(shown()).toBeNull()
  })

  it('refuses for a tab the user cannot see', () => {
    const { challenge, guest, sender } = openTab()
    notePreviewGuestHidden(sender, guest, true)

    expect(challenge(`${SITE}/admin`).held).toBe(false)
  })

  it('takes answers only from the window that shows the tab', () => {
    const { challenge, guest, shown } = openTab()
    const { callback } = challenge(`${SITE}/admin`)

    answerPreviewSignIn(openTab().sender, guest, shown()!.id, { password: 'p', username: 'u' })

    expect(callback).not.toHaveBeenCalled()
  })

  it('asks once for parallel requests to one area, one area at a time', () => {
    const { challenge, guest, sender, shown } = openTab()
    const first = challenge(`${SITE}/api/1`, { type: 'xhr' })
    const second = challenge(`${SITE}/api/2`, { type: 'xhr' })
    const other = challenge(`${SITE}/logs`, { realm: 'logs', type: 'xhr' })

    answerPreviewSignIn(sender, guest, shown()!.id, { password: 'p', username: 'u' })

    expect(first.callback).toHaveBeenCalledWith('u', 'p')
    expect(second.callback).toHaveBeenCalledWith('u', 'p')
    expect(other.callback).not.toHaveBeenCalled()
    expect(shown()).not.toBeNull()
  })

  it('takes one Cancel for every question the page has waiting, and asks again on its next load', () => {
    const { arrive, challenge, guest, leave, sender, shown } = openTab()
    const first = challenge(`${SITE}/api`, { type: 'xhr' })
    const other = challenge(`${SITE}/logs`, { realm: 'logs', type: 'xhr' })

    answerPreviewSignIn(sender, guest, shown()!.id, null)

    expect(first.callback).toHaveBeenCalledExactlyOnceWith()
    expect(other.callback).toHaveBeenCalledExactlyOnceWith()
    expect(shown()).toBeNull()

    leave()
    arrive(`${SITE}/`)
    expect(challenge(`${SITE}/logs`, { realm: 'logs', type: 'xhr' }).held).toBe(true)
  })

  it.each([
    ['the tab closes', 'destroyed', undefined],
    ['the page goes elsewhere', 'did-start-navigation', { isMainFrame: true, isSameDocument: false }],
    ['loading is stopped', 'did-stop-loading', undefined]
  ])('lets the pending request go when %s', (_name, event, payload) => {
    const { challenge, guest, shown } = openTab()
    const { callback } = challenge(`${SITE}/admin`)

    guest.emit(event, payload)

    expect(callback).toHaveBeenCalledExactlyOnceWith()
    expect(shown()).toBeNull()
  })
})

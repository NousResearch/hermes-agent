import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $selectedStoredSessionId } from '@/store/session'
import { deferred } from '@/test/deferred'

import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const originalDesktop = window.hermesDesktop

afterEach(() => {
  cleanup()
  window.hermesDesktop = originalDesktop
  $selectedStoredSessionId.set(null)
})

async function setup() {
  const pick = deferred<unknown>()
  const captured = deferred<string>()
  const leases = new Set<number>()
  let token = 0
  let waits = 0
  const capture = vi.fn(() => captured.promise)
  const rendered = render(
    <PreviewPane
      target={{ kind: 'url', label: 'Preview', source: 'https://example.com', url: 'https://example.com' }}
    />
  )
  const webview = rendered.container.querySelector('webview')!
  Object.assign(webview, {
    getWebContentsId: () => 42,
    executeJavaScript: async (code: string) => {
      if (code.includes('.wait()')) {
        waits++

        return waits === 1 ? pick.promise : new Promise(() => {})
      }

      return undefined
    }
  })
  window.hermesDesktop = {
    ...originalDesktop,
    beginPreviewGuestActivity: async () => {
      leases.add(++token)

      return token
    },
    endPreviewGuestActivity: async held => {
      leases.delete(held)
    },
    executePreviewGuestScript: async () => undefined,
    capturePreview: capture
  }
  fireEvent.click(rendered.getByRole('button', { name: 'Annotate' }))
  await waitFor(() => expect(waits).toBe(1))

  return { captured, capture, leases, pick, rendered, webview }
}

function setupGuestDocument() {
  const rendered = render(
    <PreviewPane
      target={{ kind: 'url', label: 'Preview', source: 'https://example.com', url: 'https://example.com' }}
    />
  )

  const frame = window.document.createElement('iframe')
  rendered.container.appendChild(frame)
  const guestWindow = frame.contentWindow!
  const guestDocument = frame.contentDocument!
  const webview = rendered.container.querySelector('webview')!
  let nextScript: Promise<void> | undefined
  Object.assign(webview, {
    getWebContentsId: () => 42,
    executeJavaScript: async (code: string) => {
      const delayed = nextScript
      nextScript = undefined

      if (delayed) {
        await delayed
      }

      return new Function('window', 'document', 'return (' + code + ')')(guestWindow, guestDocument)
    }
  })

  return {
    guestDocument,
    guestWindow,
    holdNextScript: () => {
      const pending = deferred<void>()
      nextScript = pending.promise

      return () => act(async () => pending.resolve())
    },
    rendered,
    webview
  }
}

const area = { rect: { height: 20, width: 40, x: 10, y: 20 }, type: 'pick-area' }

function elementPick(selector: string) {
  return {
    identity: { css: {}, html: `<h2 id="${selector.slice(1)}">x</h2>`, selector, tag: 'h2', text: 'x' },
    rect: { height: 20, width: 40, x: 10, y: 20 },
    type: 'pick-element'
  }
}

/** A guest whose Adjust write is held, so Save sits in `settle` while the user moves on. */
async function setupHeldAdjust() {
  const picks = [deferred<unknown>(), deferred<unknown>()]
  const adjusted = deferred<unknown>()
  const codes: string[] = []
  let waits = 0
  const rendered = render(
    <PreviewPane
      target={{ kind: 'url', label: 'Preview', source: 'https://example.com', url: 'https://example.com' }}
    />
  )
  const webview = rendered.container.querySelector('webview')!
  Object.assign(webview, {
    getWebContentsId: () => 42,
    executeJavaScript: async (code: string) => {
      codes.push(code)

      if (code.includes('.wait()')) {
        return picks[waits++]?.promise ?? new Promise(() => {})
      }

      if (code.includes('__hermesAnnotate.readAdjust()')) {
        return { styles: { 'font-size': '28px' } }
      }

      if (code.includes('__hermesAnnotate.adjust(')) {
        return adjusted.promise
      }

      return undefined
    }
  })
  window.hermesDesktop = {
    ...originalDesktop,
    beginPreviewGuestActivity: async () => 1,
    endPreviewGuestActivity: async () => undefined,
    executePreviewGuestScript: async () => undefined,
    capturePreview: async () => 'data:image/png;base64,AA=='
  }
  fireEvent.click(rendered.getByRole('button', { name: 'Annotate' }))
  await waitFor(() => expect(waits).toBe(1))
  await act(async () => picks[0].resolve(elementPick('#first')))
  await rendered.findByRole('form', { name: 'Comment 1' })

  return { adjusted, codes, picks, rendered, waits: () => waits }
}

describe('saving a comment while its Adjust write is still on the way', () => {
  it.each(['a new pick', 'cancel, then a pick'])('never saves the old note after %s during the wait', async move => {
    const fixture = await setupHeldAdjust()
    const { rendered } = fixture
    fireEvent.change(rendered.getByRole('textbox', { name: 'Add a comment...' }), { target: { value: 'old note' } })
    fireEvent.click(rendered.getByRole('button', { name: 'Try text, color and spacing' }))
    const size = await waitFor(() => {
      const field = rendered.container.querySelector('[data-adjust-field="font-size"]')
      expect(field).toBeTruthy()

      return field!
    })
    fireEvent.change(size, { target: { value: '36px' } })
    fireEvent.submit(rendered.getByRole('form', { name: 'Comment 1' }))

    if (move === 'cancel, then a pick') {
      fireEvent.keyDown(rendered.getByRole('form', { name: 'Comment 1' }), { key: 'Escape' })
    }

    await act(async () => fixture.picks[1].resolve(elementPick('#second')))
    await waitFor(() => expect(fixture.waits()).toBe(3))
    await act(async () =>
      fixture.adjusted.resolve({ after: { styles: { 'font-size': '36px' } }, before: { styles: {} }, ok: true })
    )

    const saved = fixture.codes.filter(code => code.includes('showPins(') && code.includes('"number":1'))
    expect(saved).toEqual([])
    expect(fixture.codes.some(code => code.includes('commitAdjust(1)'))).toBe(false)

    // The new pick is an open draft of its own, with nothing typed yet.
    expect(rendered.getByRole('form', { name: 'Comment 1' })).toBeTruthy()
    expect((rendered.getByRole('textbox', { name: 'Add a comment...' }) as HTMLInputElement).value).toBe('')
  })
})

describe('annotation document lifetime', () => {
  it.each(['cancelled-load', 'in-page'])('keeps picking usable after %s without replacing the document', async kind => {
    const fixture = await setup()
    await act(async () => {
      fixture.webview.dispatchEvent(
        Object.assign(new Event('did-start-navigation'), { isMainFrame: true, isInPlace: false })
      )
      fixture.webview.dispatchEvent(new Event(kind === 'in-page' ? 'did-navigate-in-page' : 'did-stop-loading'))
      fixture.pick.resolve(area)
    })
    await waitFor(() => expect(fixture.capture).toHaveBeenCalledOnce())
    await act(async () => fixture.captured.resolve('data:image/png;base64,AA=='))
    expect(await fixture.rendered.findByRole('form', { name: 'Comment 1' })).toBeTruthy()
    expect(fixture.leases.size).toBe(0)
  })

  it.each(['document-commit', 'conversation-change'])(
    'releases a pending crop and rejects its late draft on %s',
    async kind => {
      const fixture = await setup()
      await act(async () => fixture.pick.resolve(area))
      await waitFor(() => expect(fixture.capture).toHaveBeenCalledOnce())
      expect(fixture.leases.size).toBe(1)
      await act(async () => {
        if (kind === 'document-commit') {
          fixture.webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://example.com/next' }))
        } else {
          $selectedStoredSessionId.set('another-conversation')
        }
      })
      expect(fixture.leases.size).toBe(0)
      await act(async () => fixture.captured.resolve('data:image/png;base64,AA=='))
      expect(fixture.rendered.queryByRole('form', { name: 'Comment 1' })).toBeNull()
      expect(fixture.rendered.getByRole('button', { name: 'Annotate' })).toBeTruthy()
    }
  )

  it.each(['document-commit', 'stop', 'conversation-change', 'unmount'])(
    'leaves the page and Escape usable when a delayed install finishes after %s',
    async kind => {
      const fixture = setupGuestDocument()
      const finishInstall = fixture.holdNextScript()
      fireEvent.click(fixture.rendered.getByRole('button', { name: 'Annotate' }))
      await act(async () => {
        if (kind === 'document-commit') {
          fixture.webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://example.com/next' }))
        } else if (kind === 'stop') {
          fireEvent.click(fixture.rendered.getAllByRole('button', { name: 'Stop annotating' })[0])
        } else if (kind === 'conversation-change') {
          $selectedStoredSessionId.set('another-conversation')
        } else {
          fixture.rendered.unmount()
        }
      })
      await finishInstall()

      expect(fixture.guestDocument.querySelector('hermes-annotate')).toBeNull()
      const escape = new KeyboardEvent('keydown', { cancelable: true, key: 'Escape' })
      fixture.guestWindow.dispatchEvent(escape)
      expect(escape.defaultPrevented).toBe(false)
    }
  )

  it.each(['install', 'cleanup'])('keeps a replacement annotation usable after delayed old %s', async delayed => {
    const fixture = setupGuestDocument()
    const finishInstall = delayed === 'install' ? fixture.holdNextScript() : undefined
    fireEvent.click(fixture.rendered.getByRole('button', { name: 'Annotate' }))
    const finishCleanup = delayed === 'cleanup' ? fixture.holdNextScript() : undefined
    fireEvent.click(fixture.rendered.getAllByRole('button', { name: 'Stop annotating' })[0])
    fireEvent.click(fixture.rendered.getByRole('button', { name: 'Annotate' }))
    await finishInstall?.()
    await finishCleanup?.()

    expect(fixture.guestDocument.querySelectorAll('hermes-annotate')).toHaveLength(1)
    await act(async () => {
      fixture.guestWindow.dispatchEvent(new KeyboardEvent('keydown', { cancelable: true, key: 'Escape' }))
    })
    await waitFor(() => expect(fixture.rendered.getByRole('button', { name: 'Annotate' })).toBeTruthy())
    expect(fixture.guestDocument.querySelector('hermes-annotate')).toBeNull()
  })
})

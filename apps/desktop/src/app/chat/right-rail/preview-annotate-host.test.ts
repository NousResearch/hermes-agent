// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { ANNOTATE_CROP_PAD, annotateInPage, type AnnotateInPage } from '@/lib/preview-annotate'
import { deferred } from '@/test/deferred'

import {
  bindPreviewExecuteJavaScript,
  captureAnnotateCrop,
  type PreviewAnnotateGuest,
  syncAnnotatePins,
  waitAnnotateEvent
} from './preview-annotate-host'
import { withPreviewGuestActivity } from './preview-drive-channels'

function withoutScheduling<T>(
  this: PreviewAnnotateGuest,
  operation: (execute: PreviewAnnotateGuest['executeJavaScript']) => Promise<T>
) {
  return operation(this.executeJavaScript)
}

describe('preview annotate host', () => {
  it('calls executeJavaScript as a method so Electron can read this.getWebContentsId', async () => {
    const webview = {
      executeJavaScript(this: { getWebContentsId: () => number }, code: string) {
        expect(this.getWebContentsId()).toBe(7)
        expect(code).toBe('1+1')

        return Promise.resolve(2)
      },
      getWebContentsId: () => 7
    }

    await expect(bindPreviewExecuteJavaScript(webview)('1+1')).resolves.toBe(2)
  })

  it('never hands on a pick without a place, or something that is no event', async () => {
    const answers: unknown[] = [
      { type: 'pick-area' },
      { rect: { height: 1, width: 1, x: 1 }, type: 'reposition' },
      { __zone_symbol__state: null },
      null
    ]
    const guest = { executeJavaScript: async () => answers.shift(), withActivity: withoutScheduling }

    expect(await waitAnnotateEvent(guest)).toEqual({ type: 'lost' })
    expect(await waitAnnotateEvent(guest)).toEqual({ type: 'lost' })
    expect(await waitAnnotateEvent(guest)).toEqual({ failed: true, type: 'end' })
    expect(await waitAnnotateEvent(guest)).toEqual({ failed: true, type: 'end' })
  })

  it('tells a page nothing of the comments left on another, also when that takes over meanwhile', async () => {
    const run = vi.fn(async (_code: string) => undefined)
    const rect = { height: 1, width: 1, x: 1, y: 1 }
    const identity = { css: {}, html: '<b>Pay</b>', selector: '#pay', tag: 'b', text: 'Pay 90 euros' }
    const pin = { identity, imageDataUrl: '', kind: 'element' as const, note: 'my note', pageTitle: 'Bank', rect }

    const pins = [
      { ...pin, id: 'a', number: 1, pageUrl: 'http://site.test/one#part' },
      { ...pin, id: 'b', number: 2, pageUrl: 'http://bank.test/two', identity: { ...identity, text: 'Other' } }
    ]

    await syncAnnotatePins({ executeJavaScript: run, withActivity: withoutScheduling }, pins, 'http://site.test/one')
    const code = run.mock.calls[0][0]
    expect(code).toContain('Pay 90 euros')
    expect(code).not.toMatch(/bank|Other|my note/i)

    const showPins = vi.fn()

    const at = (href: string) =>
      new Function('window', code)({ __hermesAnnotate: { showPins }, location: new URL(href) })

    at('http://evil.test/one')
    expect(showPins).not.toHaveBeenCalled()
    at('http://site.test/one#elsewhere')
    expect(showPins).toHaveBeenCalledWith([expect.objectContaining({ number: 1, selector: '#pay' })], false, true)

    // A site that has none of them hears only that there are some.
    await syncAnnotatePins({ executeJavaScript: run, withActivity: withoutScheduling }, pins, 'http://evil.test/')
    expect(run.mock.calls[1][0]).not.toMatch(/bank|pay|Other|my note|site\.test/i)
  })

  it('pads the element crop before capture', async () => {
    const capture = vi.fn(async (_rect: unknown, _signal?: AbortSignal) => 'data:image/png;base64,AA==')

    await captureAnnotateCrop(
      { capture, executeJavaScript: vi.fn(async () => true), withActivity: withoutScheduling },
      { height: 16, width: 40, x: 10, y: 20 }
    )

    expect(capture.mock.calls[0][0]).toEqual({
      height: 16 + ANNOTATE_CROP_PAD * 2,
      width: 40 + ANNOTATE_CROP_PAD * 2,
      x: 0,
      y: 20 - ANNOTATE_CROP_PAD
    })
  })

  it.each([
    ['the overlay cannot be reached', new Error('guest is gone'), true, 0],
    ['the page was not covered', false, true, 0],
    ['something moved while the picture was taken', true, false, 1],
    ['the end cannot be confirmed', true, new Error('guest is gone'), 1]
  ])('gives no picture when %s', async (_when, begin, end, taken) => {
    const capture = vi.fn(async () => 'data:image/png;base64,AA==')
    const executeJavaScript = vi.fn(async (code: string) => {
      const answer = code.includes('beginCapture') ? begin : end

      if (answer instanceof Error) {
        throw answer
      }

      return answer
    })

    await expect(
      captureAnnotateCrop(
        { capture, executeJavaScript, withActivity: withoutScheduling },
        { height: 16, width: 40, x: 10, y: 20 }
      )
    ).rejects.toThrow()
    expect(capture).toHaveBeenCalledTimes(taken)
    expect(executeJavaScript.mock.calls.some(([code]) => code.includes('endCapture'))).toBe(true)
  })

  it.each([false, true])(
    'keeps a hidden crop awake through both real paint waits and cleanup (failure=%s)',
    async fail => {
      const previousDesktop = window.hermesDesktop
      const guestWindow = window as Window & { __hermesAnnotate?: AnnotateInPage }
      const previousOverlay = guestWindow.__hermesAnnotate
      let awake = false

      const begin = vi.fn(async () => {
        awake = true

        return 71
      })

      const end = vi.fn(async () => {
        awake = false
      })

      window.hermesDesktop = {
        beginPreviewGuestActivity: begin,
        endPreviewGuestActivity: end
      } as unknown as Window['hermesDesktop']
      let callbacks: FrameRequestCallback[] = []

      const raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
        callbacks.push(callback)

        return callbacks.length
      })

      const visibility = vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible')
      const api = annotateInPage(document)
      guestWindow.__hermesAnnotate = api
      const captured = deferred<string>()
      const cleaned = deferred<void>()

      const webview = Object.assign(document.createElement('div'), {
        getWebContentsId: () => 42,
        executeJavaScript: vi.fn(async (code: string) => {
          const result = new Function('return (' + code + ')')()

          if (code.includes('endCapture')) {
            await cleaned.promise
          }

          return result
        })
      })

      const capture = vi.fn(() => {
        expect(awake).toBe(true)

        return captured.promise
      })

      const guest: PreviewAnnotateGuest = {
        capture,
        executeJavaScript: bindPreviewExecuteJavaScript(webview),
        withActivity: (operation, signal) =>
          withPreviewGuestActivity(webview, () => operation(bindPreviewExecuteJavaScript(webview)), signal)
      }

      const frame = () => {
        // Model Chromium withholding hidden frames unless a lease is active.
        if (document.visibilityState === 'hidden' && !awake) {
          return
        }

        const batch = callbacks
        callbacks = []

        for (const callback of batch) {
          callback(0)
        }
      }

      try {
        api.install()
        api.showPins([{ kind: 'area', number: 1, rect: { height: 20, width: 40, x: 10, y: 10 } }])

        const pins = document
          .querySelector('hermes-annotate')!
          .shadowRoot!.querySelector('[data-annotate-pin="1"]')!.parentElement!

        const waiting = waitAnnotateEvent(guest)
        expect(begin).not.toHaveBeenCalled()
        const crop = captureAnnotateCrop(guest, { height: 20, width: 40, x: 10, y: 10 })
        const outcome = fail ? expect(crop).rejects.toThrow('capture failed') : expect(crop).resolves.toBe('image')
        await vi.waitFor(() => expect(pins.style.display).toBe('none'))
        visibility.mockReturnValue('hidden')
        frame()
        expect(capture).not.toHaveBeenCalled()
        frame()
        await vi.waitFor(() => expect(capture).toHaveBeenCalledOnce())
        expect(end).not.toHaveBeenCalled()

        if (fail) {
          captured.reject(new Error('capture failed'))
        } else {
          captured.resolve('image')
        }

        await vi.waitFor(() => expect(pins.style.display).toBe('block'))
        expect(awake).toBe(true)
        expect(end).not.toHaveBeenCalled()
        cleaned.resolve()
        await outcome
        expect(begin).toHaveBeenCalledOnce()
        expect(end).toHaveBeenCalledOnce()
        expect(awake).toBe(false)
        // Waiting for another annotation is still pending, without a wake lease.
        api.teardown()
        await expect(waiting).resolves.toEqual({ type: 'end' })
        expect(begin).toHaveBeenCalledOnce()
      } finally {
        api.teardown()
        raf.mockRestore()
        visibility.mockRestore()
        window.hermesDesktop = previousDesktop
        guestWindow.__hermesAnnotate = previousOverlay
      }
    }
  )
})

import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { onComposerSubmitRequest } from '@/app/chat/composer/focus'
import { $currentCwd } from '@/store/session'

import { InlinePreviewDirective } from './inline-preview-directive'

const original = window.hermesDesktop
const activation = Object.getOwnPropertyDescriptor(navigator, 'userActivation')

let stop = () => {}

afterEach(() => {
  cleanup()
  stop()
  vi.restoreAllMocks()
  $currentCwd.set('')
  window.hermesDesktop = original

  if (activation) {
    Object.defineProperty(navigator, 'userActivation', activation)
  } else {
    delete (navigator as { userActivation?: unknown }).userActivation
  }
})

/** A form in a chat whose composer answers each request with `accepted()`. */
async function mountForm(accepted: () => boolean | Promise<boolean> | undefined) {
  Object.defineProperty(navigator, 'userActivation', { configurable: true, value: { isActive: true } })
  $currentCwd.set('/work')
  window.hermesDesktop = { ...original, readFileText: async (path: string) => ({ path, text: '<p>form</p>' }) }

  const requests: string[] = []

  stop = onComposerSubmitRequest(detail => {
    requests.push(detail.text)
    detail.accepted = accepted()
  })

  const { container } = render(
    <div data-composer-surface-id="surface" data-composer-target="main">
      <InlinePreviewDirective attrs={{ file: '/work/form.html' }} streaming={false} />
    </div>
  )

  const iframe = await waitFor(() => container.querySelector('iframe') ?? Promise.reject(new Error('no frame yet')))
  const token = /var t="([^"]+)"/.exec(iframe.getAttribute('srcdoc') ?? '')?.[1]
  const posted = vi.spyOn(iframe.contentWindow!, 'postMessage').mockImplementation(() => undefined)

  return {
    acks: () => posted.mock.calls.map(([data]) => data as { ack: unknown; id: number }).map(({ ack, id }) => [id, ack]),
    press: (id: number, prompt = 'Plan B') =>
      act(async () => {
        window.dispatchEvent(
          new MessageEvent('message', {
            data: { id, prompt, token, type: 'hermes-inline-preview-intent' },
            source: iframe.contentWindow
          })
        )
      }),
    requests
  }
}

// #163477: the form showed "Sent" for an answer the chat had refused.
it.each([
  ['refuses the answer', () => Promise.resolve(false), { error: 'undelivered', ok: false }],
  ['cannot take it yet', () => undefined, { error: 'undelivered', ok: false }],
  ['takes it', () => Promise.resolve(true), { ok: true }]
])('tells the form what happened when the chat %s', async (_case, accepted, ack) => {
  const form = await mountForm(accepted)
  await form.press(7)

  expect(form.acks()).toEqual([[7, ack]])
})

it('sends an answer once however often Send is pressed before the chat has taken it', async () => {
  const answers: Array<(accepted: boolean) => void> = []
  const form = await mountForm(() => new Promise(resolve => answers.push(resolve)))
  const clock = vi.spyOn(Date, 'now')
  const at = (seconds: number) => clock.mockReturnValue(1_800_000_000_000 + seconds * 1000)

  at(0)
  await form.press(1)
  at(1.5)
  await form.press(2)
  at(3)
  await form.press(3, 'Plan C')
  expect(form.requests).toEqual(['Plan B', 'Plan C'])
  expect(form.acks()).toEqual([])

  await act(async () => answers[0](false))
  expect(form.acks()).toEqual([
    [1, { error: 'undelivered', ok: false }],
    [2, { error: 'undelivered', ok: false }]
  ])

  // It did not go, so pressing again is a new try.
  at(4.5)
  await form.press(4)
  expect(form.requests).toEqual(['Plan B', 'Plan C', 'Plan B'])
})

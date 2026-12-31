import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { onComposerSubmitRequest } from '@/app/chat/composer/focus'
import { $currentCwd } from '@/store/session'

import { InlinePreviewDirective } from './inline-preview-directive'

const original = window.hermesDesktop
const activation = Object.getOwnPropertyDescriptor(navigator, 'userActivation')

afterEach(() => {
  cleanup()
  $currentCwd.set('')
  window.hermesDesktop = original

  if (activation) {
    Object.defineProperty(navigator, 'userActivation', activation)
  } else {
    delete (navigator as { userActivation?: unknown }).userActivation
  }
})

// #163477: the form showed "Sent" for an answer the chat had refused.
it.each([
  ['refuses the answer', Promise.resolve(false), { error: 'undelivered', ok: false }],
  ['cannot take it yet', undefined, { error: 'undelivered', ok: false }],
  ['takes it', Promise.resolve(true), { ok: true }]
])('tells the form what happened when the chat %s', async (_case, accepted, ack) => {
  Object.defineProperty(navigator, 'userActivation', { configurable: true, value: { isActive: true } })
  $currentCwd.set('/work')
  window.hermesDesktop = { ...original, readFileText: async (path: string) => ({ path, text: '<p>form</p>' }) }

  const stop = onComposerSubmitRequest(detail => {
    detail.accepted = accepted
  })

  const { container } = render(
    <div data-composer-surface-id="surface" data-composer-target="main">
      <InlinePreviewDirective attrs={{ file: '/work/form.html' }} streaming={false} />
    </div>
  )

  const iframe = await waitFor(() => container.querySelector('iframe') ?? Promise.reject(new Error('no frame yet')))
  const token = /var t="([^"]+)"/.exec(iframe.getAttribute('srcdoc') ?? '')?.[1]
  const acks = vi.spyOn(iframe.contentWindow!, 'postMessage').mockImplementation(() => undefined)

  await act(async () => {
    window.dispatchEvent(
      new MessageEvent('message', {
        data: { id: 7, prompt: 'Plan B', token, type: 'hermes-inline-preview-intent' },
        source: iframe.contentWindow
      })
    )
  })

  expect(acks.mock.calls.map(([data]) => (data as { ack: unknown }).ack)).toEqual([ack])
  stop()
})

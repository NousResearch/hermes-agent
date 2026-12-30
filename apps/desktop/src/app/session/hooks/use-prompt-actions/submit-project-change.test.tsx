import { cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { trackDraftProjectChange } from '@/store/portal-project-draft'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './prompt-actions-harness'

afterEach(cleanup)

it('a tab’s first message waits until the tab is in the project just picked', async () => {
  let handle: HarnessHandle | null = null
  const requestGateway = vi.fn(async () => ({}) as never)

  await actRender(
    <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
  )

  const prompts = () => requestGateway.mock.calls.filter(call => (call as unknown[])[0] === 'prompt.submit').length
  let moved: () => void = () => undefined
  const change = trackDraftProjectChange(RUNTIME_SESSION_ID, new Promise<void>(resolve => (moved = resolve)))

  const sent = handle!.submitText('hello')
  await new Promise(resolve => setTimeout(resolve, 50))
  expect(prompts()).toBe(0)

  moved()
  await change
  await sent
  expect(prompts()).toBe(1)
})

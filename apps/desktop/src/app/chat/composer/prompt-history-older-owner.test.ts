// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/api/client'
import { FakeWebSocket } from '@/test/fake-gateway-socket'

import {
  loadPromptHistory,
  onPromptHistoryForget,
  promptHistoryEntries,
  rememberPrompt,
  resetPromptHistoryCache
} from './prompt-history'

// The composer recalls prompts from the owner's history file and appends the ones that are sent. An older
// owner has the methods and no filter, so it would store a pasted key and serve it back. The Desktop asks only
// an owner whose `client.capabilities` answer says it filters; these tests count the frames that really leave.
const frames: string[] = []

beforeEach(() => {
  frames.length = 0
  vi.stubGlobal('WebSocket', FakeWebSocket)
  const send = FakeWebSocket.prototype.send

  vi.spyOn(FakeWebSocket.prototype, 'send').mockImplementation(function (this: FakeWebSocket, raw: string) {
    frames.push(JSON.parse(raw).method)
    send.call(this, raw)
  })
})

afterEach(() => {
  FakeWebSocket.capabilities = null
  FakeWebSocket.instances = []
  resetPromptHistoryCache()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

async function connected(capabilities: Record<string, unknown>) {
  FakeWebSocket.capabilities = capabilities
  const gateway = new HermesGateway()
  await gateway.connect('ws://owner/api/ws?native_dial=fixture&ticket=t')
  await vi.waitFor(() => expect(frames).toContain('client.capabilities'))
  await gateway.waitForCapabilities()

  return gateway
}

const historyFrames = () => frames.filter(method => method.startsWith('prompt.history.'))

it('sends no prompt to an owner that did not say it filters, and recalls none from it', async () => {
  const gateway = await connected({ declines_not_shown: true })
  // A prompt that the owner did not keep leaves the cache and tells every listener: that is when this ends.
  const forgotten = new Promise<void>(resolve => {
    const off = onPromptHistoryForget(() => {
      off()
      resolve()
    })
  })

  loadPromptHistory(gateway, undefined, null)
  rememberPrompt(gateway, undefined, null, 'a plain prompt')
  await forgotten

  expect(historyFrames()).toEqual([])
  // The prompt that was cached for an instant leaves the cache again, as for any prompt the owner did not keep.
  expect(promptHistoryEntries(undefined, null, gateway)).toEqual([])
  gateway.close()
})

it('asks an owner that said it filters', async () => {
  const gateway = await connected({ canonical_prompt_history_filter: true })

  loadPromptHistory(gateway, undefined, null)
  rememberPrompt(gateway, undefined, null, 'a plain prompt')

  await vi.waitFor(() => expect(historyFrames()).toEqual(['prompt.history.list', 'prompt.history.add']))
  gateway.close()
})

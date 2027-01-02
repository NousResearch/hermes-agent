import { act, render, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { HistoryGhost, useHistorySuggestion } from '@/app/chat/composer/history-ghost'
import {
  loadPromptHistory,
  promptHistoryEntries,
  resetPromptHistoryCache,
  suggestFromHistory
} from '@/app/chat/composer/prompt-history'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import {
  activeGateway,
  gatewayRouteState,
  isActivePrimary,
  requestGatewayForAgent,
  requestGatewayForProfile
} from '@/store/gateway'
import { $gatewaySocketStates, noteGatewaySocketState } from '@/store/gateway-socket-states'
import { ensureGatewayAgent, ensureGatewayProfile } from '@/store/profile'
import { stampSecondaryProfileOwner } from '@/store/session-event-provenance'
import { clearRuntimeSessionOwners, recordRuntimeSessionEventScope } from '@/store/session-runtime-owners'

import { FakeWebSocket } from './fake-gateway-socket'

async function advance(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

function mountHistory(door: string) {
  for (const session_id of ['first', 'second']) {
    recordRuntimeSessionEventScope(
      door === 'bare'
        ? stampSecondaryProfileOwner({ session_id } as never, 'work')
        : { connectionId: 'local', profile: 'work', session_id }
    )
  }

  return renderHook(
    (sessionId: string) => {
      const { gateway } = useGatewayRequest()

      return useHistorySuggestion({ gateway, profile: 'work', sessionId })
    },
    { initialProps: 'first' }
  )
}

export function sharedHistoryCases(boot: () => Promise<() => void>) {
  beforeEach(resetPromptHistoryCache)
  afterEach(clearRuntimeSessionOwners)

  it.each(['bare', 'exact'])('loads %s history on the first shared pick', async door => {
    await boot()
    vi.useRealTimers()
    const owner = door === 'bare' ? 'work' : { connectionId: 'local', profile: 'work' }

    if (typeof owner === 'string') {
      await ensureGatewayProfile(owner)
    } else {
      await ensureGatewayAgent(owner.connectionId, owner.profile)
    }

    expect(isActivePrimary()).toBe(true)
    const gateway = activeGateway()!
    const request = vi.spyOn(gateway, 'request').mockResolvedValueOnce({ entries: ['from work'] })
    loadPromptHistory(gateway, owner, 'work')
    loadPromptHistory(gateway, owner, 'work')

    // Unrelated socket activity must not invalidate a reply from this live dial.
    noteGatewaySocketState()
    await vi.waitFor(() => expect(promptHistoryEntries(owner, 'work', gateway)).toEqual(['from work']))
    expect(request).toHaveBeenCalledExactlyOnceWith('prompt.history.list', { profile: 'work' })
  })

  it.each(['bare', 'exact'])('keeps a pending send across %s shared chats with a secondary foreground', async door => {
    await boot()
    const primary = FakeWebSocket.instances[0]!
    const pick = ensureGatewayProfile('coder')
    await advance()
    await pick
    expect(isActivePrimary()).toBe(false)
    const reads: (() => void)[] = []
    const methods: string[] = []
    const send = primary.send.bind(primary)
    vi.spyOn(primary, 'send').mockImplementation(raw => {
      const { id, method } = JSON.parse(raw)
      if (!method?.startsWith('prompt.history.')) {
        return send(raw)
      }
      methods.push(method)
      if (method === 'prompt.history.list') {
        const data = JSON.stringify({ jsonrpc: '2.0', id, result: { entries: ['old'] } })
        reads.push(() => primary['emit']('message', { data }))
      }
    })
    const { result, rerender } = mountHistory(door)
    await advance()
    expect(reads).toHaveLength(1)
    result.current.remember('work just sent')
    await advance()
    result.current.candidates()
    await advance()
    // Deliver every pre-append snapshot in order while the append stays pending.
    for (const reply of reads) {
      reply()
      await advance()
    }
    rerender('second')
    expect.soft(suggestFromHistory('work j', result.current.candidates())).toBe('ust sent')
    expect(methods).toEqual(['prompt.history.list', 'prompt.history.add'])
  })

  it.each(['bare', 'exact'])('clears the idle %s ghost while the shared route is unresolved', async door => {
    const move = await boot()
    const request = vi.spyOn(activeGateway()!, 'request').mockResolvedValue({ entries: ['work suggestion'] })
    vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
    const editor = render(<div contentEditable data-slot={RICH_INPUT_SLOT} role="textbox" tabIndex={0} />).getByRole(
      'textbox'
    ) as HTMLDivElement
    editor.focus()
    editor.textContent = 'wor'
    window.getSelection()!.collapse(editor.firstChild, 3)
    const before = $gatewaySocketStates.get()
    const { result } = mountHistory(door)
    const ghost = render(
      <HistoryGhost
        candidates={result.current.candidates}
        disabled={false}
        editorRef={{ current: editor }}
        onBeforeAccept={vi.fn()}
        trigger={null}
      />
    )
    await advance(64)
    expect(ghost.queryByText('k suggestion')).not.toBeNull()
    // A repeat resolution on the same primary must not wake the focused editor again.
    if (door === 'bare') {
      await requestGatewayForProfile('work', 'ping')
    } else {
      await requestGatewayForAgent('local', 'work', 'ping')
    }
    await advance(180_000)
    expect(request.mock.calls.filter(([method]) => method === 'prompt.history.list')).toHaveLength(1)
    expect.soft($gatewaySocketStates.get() - before).toBe(1)
    act(move)
    await advance(1000)
    expect(gatewayRouteState(door === 'bare' ? null : 'local', 'work').gateway).toBeNull()
    expect(result.current.candidates()).toEqual([])
    expect(ghost.queryByText('k suggestion')).toBeNull()
    expect($gatewaySocketStates.get() - before).toBe(2)
  })
}

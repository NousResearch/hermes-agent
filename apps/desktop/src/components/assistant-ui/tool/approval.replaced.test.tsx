import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { JsonRpcGatewayClient } from '@hermes/shared'
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import type * as MotionReact from 'motion/react'
import type * as React from 'react'
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { HermesGateway } from '@/api/client'
import { registerFloatingComposer } from '@/app/chat/composer/floating-target'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { handleInputRequestEvent } from '@/app/session/hooks/use-message-stream/gateway-event/input-requests'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { handleApprovalKey, releaseApprovalKey, spendHeldApprovalKey } from '@/lib/keybinds/approval-keys'
import { $gateway } from '@/store/gateway'
import { clearNotifications } from '@/store/notifications'
import { clearAllPrompts, replayPendingApproval, setApprovalRequest } from '@/store/prompts'
import { rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { ApprovalPlacementContext, PendingApprovalStack } from './approval'

const motionPreference = vi.hoisted(() => ({ reduced: false }))

vi.mock('motion/react', async original => ({
  ...(await original<typeof MotionReact>()),
  useReducedMotion: () => motionPreference.reduced
}))

let answers: [string, unknown][] = []
let covered = false

function park(id: string, sessionId = 's') {
  rememberServerRequest({
    fail: vi.fn(),
    id,
    method: 'approval',
    params: {},
    respond: answer => void answers.push([id, answer])
  })
  setApprovalRequest({ command: `command ${id}`, description: '', requestId: id, serverRequestId: id, sessionId })
}

/** The gateway closes a card this window did not answer: it timed out, or another window answered it. */
function settle(id: string, reason = 'timeout') {
  const payload = { execution_generation: 1, prompt_id: id, reason }

  act(() => {
    handleInputRequestEvent({
      deps: { flushQueuedDeltas: vi.fn(), updateSessionState: vi.fn() },
      event: { payload, session_id: 's', type: 'approval.settled' },
      fromActiveSource: () => true,
      occurredAt: 1,
      payload,
      sessionId: 's'
    } as unknown as GatewayEventContext)
  })
}

function Panel({
  paneVisible = true,
  placement = 'inline'
}: {
  paneVisible?: boolean
  placement?: 'floating' | 'inline'
}) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages: [], onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ApprovalPlacementContext.Provider value={placement}>
        <PaneVisibleContext value={paneVisible}>
          <PendingApprovalStack />
        </PaneVisibleContext>
      </ApprovalPlacementContext.Provider>
    </AssistantRuntimeProvider>
  )
}

/** True when the approval shortcuts took the key, so nothing behind them saw it. */
function press(key: 'Enter' | 'Escape', repeat = false): boolean {
  const event = new KeyboardEvent('keydown', { cancelable: true, key, repeat })
  act(() => void handleApprovalKey(event))

  return event.defaultPrevented
}

const card = (id: string) => window.document.querySelector<HTMLElement>(`[data-stack-key="${id}"]`)
const run = (id: string) => card(id)!.querySelector<HTMLButtonElement>('[data-approval-run]')!
const live = (id: string) => waitFor(() => expect(run(id).disabled).toBe(false), { timeout: 4000 })

beforeEach(() => {
  stubMenuDomApis()
  stubResizeObserver()
  answers = []
  covered = false
  // jsdom has no layout: what is painted at the card is the stack itself, or something over it.
  window.document.elementFromPoint = () => window.document.querySelector(covered ? 'body' : '[data-slot="card-stack"]')
  $activeSessionId.set('s')
  $gateway.set({ request: vi.fn().mockResolvedValue({}) } as unknown as HermesGateway)
})

afterEach(() => {
  cleanup()
  releaseApprovalKey()
  clearAllPrompts()
  clearNotifications()
  resetServerRequestsForTests()
  $activeSessionId.set(null)
  $gateway.set(null)
  motionPreference.reduced = false
})

describe.each([
  ['inline', false],
  ['floating', false],
  ['inline', true]
] as const)(
  'a request that replaces one this window did not answer (%s stack, reduced motion %s)',
  (placement, reduced) => {
    beforeEach(() => {
      motionPreference.reduced = reduced
      park('A')
      park('B')
      render(<Panel placement={placement} />)
    })

    it('takes no Enter, Escape or click until it alone has been in view, then takes a fresh one', async () => {
      settle('A')
      expect([press('Enter'), press('Escape')], 'the shortcuts reached the chat behind the card').toEqual([true, true])
      releaseApprovalKey()
      fireEvent.click(run('B'))
      expect(answers).toEqual([])
      expect(card('B')!.hasAttribute('inert')).toBe(true)

      await waitFor(() => expect(card('A')).toBeNull())
      const alone = performance.now()
      press('Enter')
      releaseApprovalKey()
      fireEvent.click(run('B'))
      expect(answers, 'B answered as soon as A was gone, before anyone could read it').toEqual([])

      await live('B')
      expect(performance.now() - alone).toBeGreaterThan(400)
      press('Enter')
      await waitFor(() => expect(answers).toEqual([['B', { choice: 'once' }]]))
    })

    it('takes a key held through the change only after it is released and pressed again', async () => {
      settle('A')
      press('Enter')
      await live('B')
      expect(press('Enter', true)).toBe(true)
      expect(answers).toEqual([])

      releaseApprovalKey()
      press('Enter')
      await waitFor(() => expect(answers).toEqual([['B', { choice: 'once' }]]))
    })
  }
)

describe('what the pause covers', () => {
  it('a card another window answered', () => {
    park('A')
    park('B')
    render(<Panel placement="inline" />)
    settle('A', 'resolved')
    press('Enter')
    fireEvent.click(run('B'))
    expect(answers).toEqual([])
  })

  it('a held key that answered A, when B then expires in front of C', async () => {
    for (const id of ['A', 'B', 'C']) {
      park(id)
    }

    render(<Panel placement="inline" />)
    press('Enter')
    await live('B')
    settle('B')
    await live('C')
    press('Enter', true)
    expect(answers).toEqual([['A', { choice: 'once' }]])
  })

  it('no next request yet: the keys meant for the expired card stay off the chat, and one that arrives then waits', async () => {
    park('A')
    render(<Panel placement="inline" />)
    settle('A')
    expect([press('Enter'), press('Escape')]).toEqual([true, true])
    releaseApprovalKey()
    act(() => park('B'))
    press('Enter')
    fireEvent.click(run('B'))
    expect(answers).toEqual([])
    await live('B')
  })

  it('Escape over a draft, which would stop the turn; Enter there still belongs to the draft', () => {
    park('A')
    render(<Panel placement="inline" />)
    settle('A')
    const draft = window.document.createElement('div')
    draft.dataset.slot = RICH_INPUT_SLOT
    draft.setAttribute('contenteditable', 'true')
    draft.textContent = 'keep this'
    window.document.body.append(draft)

    const pressIn = (key: string) => {
      const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key })
      draft.addEventListener('keydown', () => void handleApprovalKey(event), { once: true })
      draft.dispatchEvent(event)

      return event.defaultPrevented
    }

    expect([pressIn('Escape'), pressIn('Enter')]).toEqual([true, false])
    draft.remove()
  })

  it('not the user’s own answer: the next request is live at once', async () => {
    park('A')
    park('B')
    render(<Panel placement="inline" />)
    fireEvent.click(run('A'))
    await waitFor(() => expect(card('B')).not.toBeNull())
    expect(card('A'), 'A is still leaving').not.toBeNull()
    expect(run('B').disabled).toBe(false)
  })
})

const pause = (ms: number) => act(() => new Promise<void>(resolve => setTimeout(resolve, ms)))

function hideWindow(hidden: boolean) {
  Object.defineProperty(window.document, 'hidden', { configurable: true, value: hidden })
  act(() => void window.document.dispatchEvent(new Event('visibilitychange')))
}

describe('time that does not count as seeing the new request', () => {
  afterEach(() => void Reflect.deleteProperty(window.document, 'hidden'))

  const ways: Record<string, (hidden: boolean, rerender: (ui: React.ReactElement) => void) => void> = {
    'a dialog, a menu or the edge of the scroller over the card': hidden => void (covered = hidden),
    'another tab or page in front of the chat': (hidden, rerender) => rerender(<Panel paneVisible={!hidden} />),
    'the window hidden': hidden => hideWindow(hidden)
  }

  it.each(Object.keys(ways))('%s: the pause starts when the card is back in view', async way => {
    park('A')
    park('B')
    const { rerender } = render(<Panel />)
    ways[way](true, rerender)
    settle('A')
    await pause(1000)

    ways[way](false, rerender)
    press('Enter')
    releaseApprovalKey()
    fireEvent.click(run('B'))
    expect(answers, 'B answered before anyone saw it').toEqual([])

    await pause(300)
    ways[way](true, rerender)
    await pause(100)
    ways[way](false, rerender)
    await pause(300)
    press('Enter')
    releaseApprovalKey()
    expect(answers, 'two short looks were added up').toEqual([])

    await live('B')
    press('Enter')
    await waitFor(() => expect(answers).toEqual([['B', { choice: 'once' }]]))
  })

  it.each([
    ['its top', 0, true],
    ['its middle', -700, true],
    ['its end with the buttons', -1200, true],
    ['only a sliver of it', 240, false]
  ])('a card far taller than its pane, showing %s', async (_, top, answerable) => {
    const box = HTMLElement.prototype.getBoundingClientRect

    const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      return this.dataset.slot === 'card-stack-front' ? new DOMRect(0, top, 400, 1500) : box.call(this)
    })

    onTestFinished(() => rect.mockRestore())
    // The pane shows 300 px.
    window.document.elementFromPoint = (_x, y) =>
      window.document.querySelector(y >= 0 && y < 300 ? '[data-slot="card-stack"]' : 'body')
    park('A')
    park('B')
    render(<Panel />)
    settle('A')
    fireEvent.click(run('B'))
    expect(answers).toEqual([])

    if (answerable) {
      await live('B')
    } else {
      await pause(1500)
      expect(run('B').disabled).toBe(true)
    }
  })

  it.each([
    ['queued behind A', true],
    ['asked for only after A expired', false]
  ])('another chat opened in the same pane while A expired, B %s', async (_, queued) => {
    park('A')

    if (queued) {
      park('B')
    }

    park('other', 'other-chat')
    render(<Panel />)
    act(() => $activeSessionId.set('other-chat'))
    expect(run('other').disabled, 'a card that replaced nothing is live as soon as its chat is opened').toBe(false)
    settle('A')
    await pause(700)

    if (!queued) {
      act(() => park('B'))
    }

    act(() => $activeSessionId.set('s'))
    press('Enter')
    releaseApprovalKey()
    expect(answers).toEqual([])
    await live('B')
  })

  it('holds back nothing in the turn after the one whose request expired', () => {
    park('A')
    settle('A')
    clearAllPrompts('s', 'turn-end')
    park('B')
    render(<Panel />)
    expect(run('B').disabled).toBe(false)
  })

  it('never holds back a request that replaced nothing and arrived while its chat was hidden', async () => {
    const { rerender } = render(<Panel paneVisible={false} />)
    act(() => park('A'))
    rerender(<Panel />)
    press('Enter')
    await waitFor(() => expect(answers).toEqual([['A', { choice: 'once' }]]), { timeout: 200 })
  })
})

it('a card replaced in another chat does not stop the key held in this one', async () => {
  park('A')
  park('B')
  render(<Panel />)
  press('Enter')
  await live('B')
  spendHeldApprovalKey(window.document.createElement('div'))
  press('Enter', true)
  await waitFor(() => expect(answers.map(([id]) => id)).toEqual(['A', 'B']))
})

describe('the next request comes long after the first expired', () => {
  /** The expired card is gone and its pause over; the rest of *ms* is only a jump of the clock. */
  const later = async (ms: number) => {
    await waitFor(() => expect(window.document.querySelector('[data-stack-waiting], [data-stack-key]')).toBeNull(), {
      timeout: 4000
    })
    vi.useFakeTimers({ toFake: ['Date', 'performance', 'setTimeout'] })
    await act(() => vi.advanceTimersByTimeAsync(ms))
    vi.useRealTimers()
  }

  const attempts: Record<string, () => void> = {
    Enter: () => void press('Enter'),
    Escape: () => void press('Escape'),
    click: () => void fireEvent.click(run('B'))
  }

  it.each([2000, 30_000].flatMap(ms => Object.keys(attempts).map(how => [ms, how] as const)))(
    '%i ms later, %s in its first half second answers nothing',
    async (ms, how) => {
      park('A')
      render(<Panel />)
      settle('A')
      await later(ms)
      act(() => park('B'))

      const arrived = performance.now()

      while (performance.now() - arrived < 400) {
        attempts[how]()
        releaseApprovalKey()
        await pause(50)
      }

      expect(answers).toEqual([])
      await live('B')
      press('Enter')
      await waitFor(() => expect(answers).toEqual([['B', { choice: 'once' }]]))
    }
  )

  it('waits after every expiry, and not after the user’s own answer', async () => {
    park('A')
    render(<Panel />)
    settle('A')
    await later(2000)
    act(() => park('B'))
    await live('B')
    fireEvent.click(run('B'))
    await later(2000)
    expect(answers.map(([id]) => id)).toEqual(['B'])

    act(() => park('C'))
    expect(run('C').disabled, 'nothing expired since the user answered').toBe(false)
    settle('C')
    await later(2000)
    act(() => park('D'))
    fireEvent.click(run('D'))
    expect(answers.map(([id]) => id)).toEqual(['B'])
  })

  it('keeps waiting when the late request expires unseen, also with nothing behind it', async () => {
    park('A')
    render(<Panel />)
    settle('A')
    await later(2000)
    act(() => park('B'))
    await pause(100)
    settle('B')
    expect([press('Enter'), press('Escape')], 'the shortcuts reached the chat').toEqual([true, true])
    releaseApprovalKey()
    await later(2000)
    act(() => park('C'))
    fireEvent.click(run('C'))
    expect(answers).toEqual([])
  })

  it('is live at once in the next turn, and when it replaced nothing', async () => {
    render(<Panel />)
    act(() => park('A'))
    expect(run('A').disabled).toBe(false)
    settle('A')
    await later(2000)
    act(() => clearAllPrompts('s', 'turn-end'))
    act(() => park('B'))
    expect(run('B').disabled).toBe(false)
  })

  it('does not wait again once it was live: pane hidden and shown, stack mounted anew', async () => {
    park('A')
    const { rerender, unmount } = render(<Panel />)
    settle('A')
    await later(2000)
    act(() => park('B'))
    rerender(<Panel placement="floating" />)
    expect(run('B').disabled, 'the other placement skipped the wait').toBe(true)
    await live('B')

    rerender(<Panel paneVisible={false} />)
    await pause(100)
    rerender(<Panel />)
    expect(run('B').disabled).toBe(false)

    unmount()
    render(<Panel />)
    expect(run('B').disabled).toBe(false)
  })

  it('waits when the first one ended while this window was disconnected', async () => {
    park('A')
    render(<Panel />)
    const request = vi.fn().mockResolvedValue({ approvals: [] })
    await act(() => replayPendingApproval({ request } as unknown as HermesGateway, 's'))
    expect(card('A')?.dataset.stackActive).not.toBe('true')
    await later(2000)
    act(() => park('B'))
    fireEvent.click(run('B'))
    expect(answers).toEqual([])
  })
})

describe('a replaced card, the screen reader and the other chats', () => {
  const spoken = () => Array.from(window.document.querySelectorAll('[aria-live] p'), line => line.textContent)

  it('speaks the request behind an expired one once, and one asked for only after that', async () => {
    park('speech-A')
    park('speech-B')
    render(<Panel />)
    settle('speech-A')
    await live('speech-B')
    settle('speech-B')
    act(() => park('speech-C'))
    await live('speech-C')
    expect(spoken()).toEqual([
      'Approval needed: Hermes asks to run a command · 1 of 2',
      'Approval needed: Hermes asks to run a command · 2 of 2',
      'Approval needed: Hermes asks to run a command'
    ])
  })

  it('speaks a replacement that carries no approval id', async () => {
    const ask = (serverRequestId: string) =>
      setApprovalRequest({ command: serverRequestId, description: '', serverRequestId, sessionId: 's' })

    ask('old-gateway-A')
    render(<Panel />)
    act(() => {
      clearAllPrompts('s')
      ask('old-gateway-B')
    })
    await waitFor(() => expect(spoken()).toHaveLength(2))
  })

  it.each([
    ['ended first', { resolved: 0 }, []],
    ['was still open', { resolved: 1 }, ['Approved once: command']]
  ])('calls an answer given only if its request %s', async (_, reply, lines) => {
    const request = vi.fn(async (method: string) => (method === 'approval.respond' ? reply : {}))
    $gateway.set({ request } as unknown as HermesGateway)
    setApprovalRequest({ command: 'command', description: '', requestId: `late-${_}`, sessionId: 's' })
    render(<Panel />)
    fireEvent.click(window.document.querySelector<HTMLElement>('[data-approval-run]')!)
    await waitFor(() => expect(request.mock.calls.map(([method]) => method)).toContain('approval.respond'))
    await pause(50)
    expect(spoken().slice(1)).toEqual(lines)
  })

  it.each([
    ['already_resolved', []],
    ['resolved', ['Approved once: command']]
  ])('waits for the session owner’s receipt (%s) before calling a live card answered', async (status, lines) => {
    const id = `receipt-${status}`
    const client = new HermesGateway()
    onTestFinished(() => {
      client.close()
      vi.restoreAllMocks()
    })
    vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
    vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockImplementation(async method => {
      if (method === 'approval.respond') {
        return { prompt_id: id, status } as never
      }

      const prompt = {
        choices: ['once', 'deny'],
        command: 'command',
        execution_generation: 2,
        kind: 'approval',
        prompt_id: id
      }

      return { execution_generation: 2, prompts: [prompt], revision: 1, session_id: 's' } as never
    })
    client.onRequest(request => {
      rememberServerRequest(request)
      setApprovalRequest({ command: 'command', description: '', requestId: id, serverRequestId: id, sessionId: 's' })
    })
    $gateway.set(client)
    await client.connect('ws://localhost/api/ws?native_dial=fixture&ticket=test')
    await client.request('session.resume', { session_id: 's' })
    render(<Panel />)
    fireEvent.click(run(id))
    await waitFor(() => expect(card(id)).toBeNull())
    await pause(50)
    expect(spoken().slice(1)).toEqual(lines)
  })

  it('keeps the keyboard and its keys in this chat while the card waits, though another chat holds the message box', async () => {
    const elsewhere = vi.fn()
    // Voice input can pin the message box to one chat while the keyboard is on the other chat's card.
    const unregister = registerFloatingComposer('tile:a', { groupId: 'zone', target: 'tile:a' })
    park('A')
    park('B')
    render(
      <>
        <section data-composer-surface-id="tile:a" data-composer-target="tile:a">
          <div data-approval-stack="">
            <article data-stack-active="true">
              <button data-approval-deny="" onClick={elsewhere} />
              <button data-approval-run="" onClick={elsewhere} />
            </article>
          </div>
        </section>
        <section data-composer-surface-id="tile:b" data-composer-target="tile:b">
          <Panel />
        </section>
      </>
    )
    window.document.elementFromPoint = () => card('B')

    const pressFocused = (key: string) => {
      const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key })
      const target = window.document.activeElement!
      target.addEventListener('keydown', () => act(() => void handleApprovalKey(event)), { once: true })
      target.dispatchEvent(event)
      releaseApprovalKey()

      return event.defaultPrevented
    }

    act(() => run('A').focus())
    settle('A')
    await waitFor(() => expect(card('A')).toBeNull())
    expect([pressFocused('Enter'), pressFocused('Escape')]).toEqual([true, true])
    expect(elsewhere, 'the key went on to the other chat').not.toHaveBeenCalled()
    expect(answers).toEqual([])

    await live('B')
    await waitFor(() => expect(card('B')!.contains(window.document.activeElement)).toBe(true))
    pressFocused('Enter')
    await waitFor(() => expect(answers).toEqual([['B', { choice: 'once' }]]))
    expect(elsewhere).not.toHaveBeenCalled()
    unregister()
  })
})

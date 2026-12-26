import { describe, expect, it, vi } from 'vitest'

import { createOwnerPromptHistory, type HistoryGateway, PROMPT_HISTORY_MAX } from '../lib/ownerPromptHistory.js'

// The owner decides what a prompt history may hold (its redactor, its file). These tests give the TUI a
// stand-in owner whose verdict depends on the prompt, and check what the TUI recalls afterwards.
const REFUSED = 'a prompt the owner refuses'
const ERRORED = 'a prompt the owner answers with an error'
const UNSAID = 'a prompt the owner keeps without saying so'
const TRUTHY = 'a prompt the owner answers with a truthy number'

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

type List = () => Promise<{ entries: string[] }>

function owner(over: { filters?: boolean; lists?: List[] } = {}) {
  const lists = [...(over.lists ?? [])]

  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'prompt.history.list') {
      return (lists.shift() ?? (async () => ({ entries: [] })))()
    }

    if (params?.text === ERRORED) {
      throw new Error('permission_denied')
    }

    if (params?.text === TRUTHY) {
      return { ok: true, remembered: 1 }
    }

    return params?.text === UNSAID ? { ok: true } : { ok: true, remembered: params?.text !== REFUSED }
  })

  return { gw: { promptHistoryFilter: over.filters ?? true, request } as unknown as HistoryGateway, request }
}

const sent = (request: ReturnType<typeof owner>['request']) =>
  request.mock.calls.filter(([method]) => method === 'prompt.history.add').map(([, params]) => params?.text)

describe('the TUI prompt history recalls what the owner kept', () => {
  it('only after the owner answered remembered: true', async () => {
    const { gw, request } = owner()
    const history = createOwnerPromptHistory(gw)

    history.push('  kept prompt \n')
    expect(history.ring).toEqual([]) // nothing is on the Up arrow before the owner has answered

    for (const text of [REFUSED, ERRORED, UNSAID, TRUTHY, '   ']) {
      history.push(text) // refused, failed, silent about it, a truthy number, blank: none of them is ever recalled
    }

    await flush()
    expect(history.ring).toEqual(['kept prompt'])
    expect(sent(request)).toEqual(['kept prompt', REFUSED, ERRORED, UNSAID, TRUTHY]) // a blank prompt is not even sent

    history.push('other')
    history.push('kept prompt') // a repeat moves to the newest place, as the owner's list has it
    await flush()
    expect(history.ring).toEqual(['other', 'kept prompt'])

    for (let i = 0; i <= PROMPT_HISTORY_MAX; i++) {
      history.push(`prompt ${i}`)
    }

    await flush()
    expect([history.ring.length, history.ring[0], history.ring.at(-1)]).toEqual([
      PROMPT_HISTORY_MAX,
      'prompt 1',
      `prompt ${PROMPT_HISTORY_MAX}`
    ])

    // An owner that does not advertise the filter (older than #170659: it has the methods, stores every prompt
    // and serves the whole file) or no owner at all: nothing is asked, nothing is sent, nothing is recalled.
    const unfiltered = owner({
      filters: false,
      lists: [async () => ({ entries: ['a credential an older TUI wrote'] })]
    })
    const alone = createOwnerPromptHistory(unfiltered.gw)

    await alone.load()
    alone.push('typed with no filtering owner')
    await flush()
    expect(unfiltered.request).not.toHaveBeenCalled()
    expect(alone.ring).toEqual([])
  })

  it('lists newest first, keeps what was kept while the list was out, and is not shut out by a failed read', async () => {
    let answer: (list: { entries: string[] }) => void = () => {}

    const { gw, request } = owner({
      lists: [
        () => new Promise(resolve => (answer = resolve)),
        async () => {
          throw new Error('not connected')
        },
        async () => ({ entries: ['from the file', 'older'] })
      ]
    })

    const history = createOwnerPromptHistory(gw)
    const loading = history.load()

    void history.load() // a second ready while the first read is out: no second read
    history.push('typed meanwhile')
    history.push('from the file') // sent again: it moves to the newest place
    history.push('typed meanwhile') // and so does this one, the second time
    await flush() // the owner kept all three before its list arrives
    answer({ entries: ['from the file', 7, null, 'older'] as unknown as string[] }) // newest first; only strings count
    await loading

    expect(history.ring).toEqual(['older', 'from the file', 'typed meanwhile'])

    await history.load() // the read fails: the ring is as it was
    expect(history.ring).toEqual(['older', 'from the file', 'typed meanwhile'])

    await history.load() // and the next read is still asked for
    expect(history.ring).toEqual(['older', 'from the file'])
    expect(request.mock.calls.filter(([method]) => method === 'prompt.history.list')).toHaveLength(3)
  })
})

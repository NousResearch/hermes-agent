import { describe, expect, it } from 'vitest'

import { responseTurnWorkFoldSignature, type StretchWorkFold } from './response-group'
import { ALL_PARTS, type TurnWorkFold } from './turn-work-fold'

const call = (id: string) => ({ args: {}, toolCallId: id, toolName: 'terminal', type: 'tool-call' })
const thought = { text: 'thinking', type: 'reasoning' }
const said = (text: string) => ({ text, type: 'text' })
const prompt = { content: [said('question')], id: 'prompt', role: 'user' }
const reply = (id: string, content: unknown[]) => ({ content, id, role: 'assistant' })

// An async delegation result, and a background process notice: both continue the response.
const delegation = (id: string) => ({
  content: [said('Subagent Task Completed')],
  id,
  metadata: { custom: { asyncResult: 'done' } },
  role: 'system'
})

const processNotice = (id: string) => ({
  content: [said('[IMPORTANT: Background process proc_1 finished with exit code 0]')],
  id,
  role: 'user'
})

function stretches(messages: { id: string; role: string; content: unknown }[]): StretchWorkFold[] {
  const ids = messages.filter(message => message.id !== 'prompt').map(message => message.id)
  const signature = responseTurnWorkFoldSignature([prompt, ...messages], ids, 'prompt')

  return signature ? (JSON.parse(signature) as StretchWorkFold[]) : []
}

/** The section's folds taken together: which parts fold, whichever turn's line they sit under. */
function fold(
  messages: { id: string; role: string; content: unknown }[]
): null | Pick<TurnWorkFold, 'cutoffs' | 'lateAfter'> {
  const folds = stretches(messages)

  return folds.length
    ? {
        cutoffs: Object.assign({}, ...folds.map(f => f.cutoffs)),
        lateAfter: Object.assign({}, ...folds.map(f => f.lateAfter))
      }
    : null
}

describe('a response fold across background deliveries', () => {
  it('folds a plain turn up to its last thought or call, its answer left out', () => {
    expect(fold([reply('a', [thought, call('t1'), thought, said('FINAL')])])?.cutoffs).toEqual({ a: 2 })
    // The live view spreads the same turn over two bubbles.
    expect(fold([reply('a', [thought, call('t1')]), reply('b', [thought, said('FINAL')])])?.cutoffs).toEqual({
      a: ALL_PARTS,
      b: 0
    })
  })

  it('keeps the answer written before a delegation result visible, and folds the turn it woke', () => {
    const result = fold([
      reply('a', [thought, call('t1'), said('ANSWER A')]),
      delegation('bg'),
      reply('b', [thought, call('t2'), thought, said('ANSWER B')])
    ])

    // Before the fix, `a` was cut at ALL_PARTS: ANSWER A folded away with the work.
    expect(result?.cutoffs).toEqual({ a: 1, b: 2 })
  })

  it('folds each stretch on its own across successive deliveries', () => {
    expect(
      fold([
        reply('a', [thought, call('t1'), said('ANSWER A')]),
        delegation('bg1'),
        delegation('bg2'),
        reply('b', [thought, call('t2'), thought, said('ANSWER B')])
      ])?.cutoffs
    ).toEqual({ a: 1, b: 2 })

    expect(
      fold([
        reply('a', [call('t1'), said('A')]),
        delegation('bg'),
        reply('b', [call('t2'), said('B')]),
        processNotice('proc'),
        reply('c', [call('t3'), said('C')])
      ])?.cutoffs
    ).toEqual({ a: 0, b: 0, c: 0 })
  })

  it('still folds the work before a delivery when the turn it woke called no tool', () => {
    expect(
      fold([reply('a', [thought, call('t1'), said('A')]), delegation('bg'), reply('b', [said('B')])])?.cutoffs
    ).toEqual({ a: 1 })
  })

  it('gives each turn its own "Worked for" line where its work was', () => {
    const timed = (id: string, content: unknown[], durationS: number) => ({
      ...reply(id, content),
      metadata: { custom: { durationS } }
    })

    expect(
      stretches([
        timed('a', [call('t1'), said('A')], 12),
        delegation('bg'),
        timed('b', [call('t2'), said('B')], 30)
      ]).map(f => [f.startId, f.durationS])
    ).toEqual([
      ['a', 12],
      ['b', 30]
    ])

    // A turn the backend started after the answer (a background job's wake), stopped before it
    // wrote anything: its calls keep a line of their own under the answer, not the earlier turn's.
    const woken = { ...reply('w', [call('t2'), call('t3')]), metadata: { custom: { afterHiddenPrompt: true } } }

    expect(stretches([reply('a', [call('t1'), said('A')]), woken]).map(f => [f.startId, f.cutoffs])).toEqual([
      ['a', { a: 0 }],
      ['w', { w: 1 }]
    ])

    // Live, the wake draws no row; stored, its notice does. Either way it is the section's second
    // turn, so an opened line stays open when stored rows replace the live ones.
    const live = stretches([reply('a', [call('t1'), said('A')]), woken])
    const stored = stretches([reply('a', [call('t1'), said('A')]), processNotice('proc'), woken])

    expect(live.map(f => f.ordinal)).toEqual(stored.map(f => f.ordinal))
    // Back-to-back deliveries open empty stretches; they do not shift the count either.
    expect(
      stretches([reply('a', [call('t1'), said('A')]), delegation('bg1'), delegation('bg2'), woken]).map(f => f.ordinal)
    ).toEqual(live.map(f => f.ordinal))
  })

  it('leaves a turn that called no tool unfolded', () => {
    expect(fold([reply('a', [thought, said('FINAL')])])).toBeNull()
  })

  it('keeps the answer visible when a late thought or call lands after it', () => {
    // A new bubble of reasoning after the answer.
    expect(fold([reply('a', [thought, call('t1'), said('FINAL')]), reply('b', [thought])])?.cutoffs).toEqual({
      a: 1,
      b: ALL_PARTS
    })
    // A new bubble holding a late tool call.
    expect(fold([reply('a', [call('t1'), said('FINAL')]), reply('b', [call('late')])])?.cutoffs).toEqual({
      a: 0,
      b: ALL_PARTS
    })
    // A late thought in the same bubble, after the text.
    expect(fold([reply('a', [call('t1'), said('FINAL'), thought])])?.cutoffs).toEqual({ a: 0 })
  })

  it("folds late calls merged into the answer's bubble, per stretch", () => {
    // History appends a settled late call to the answer's bubble; the answer text stays out of the fold.
    expect(fold([reply('a', [said('FINAL'), call('late')])])?.lateAfter).toEqual({ a: 0 })
    expect(
      fold([
        reply('a', [call('t1'), said('A'), call('late')]),
        delegation('bg'),
        reply('b', [said('B'), call('late2')])
      ])?.lateAfter
    ).toEqual({ a: 1, b: 0 })
  })

  it('folds nothing while the turn is live', () => {
    const messages = [prompt, reply('a', [call('t1'), said('A')])]

    expect(responseTurnWorkFoldSignature(messages, ['a'], 'prompt', 'a')).toBe('')
  })
})

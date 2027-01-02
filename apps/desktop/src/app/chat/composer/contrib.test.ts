import { afterEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'

import {
  COMPOSER_AREAS,
  type ComposerKeydownHandler,
  type ComposerMiddleware,
  runComposerKeydown,
  runComposerMiddleware
} from './contrib'

const disposers: Array<() => void> = []

function addMiddleware(id: string, handler: ComposerMiddleware['handler'], order?: number) {
  disposers.push(
    registry.register({ id, area: COMPOSER_AREAS.middleware, order, data: { handler } satisfies ComposerMiddleware })
  )
}

function addKeydown(id: string, handler: ComposerKeydownHandler['handler'], order?: number) {
  disposers.push(
    registry.register({ id, area: COMPOSER_AREAS.keydown, order, data: { handler } satisfies ComposerKeydownHandler })
  )
}

const keydown = (key = 'Enter', mods: { metaKey?: boolean } = {}) =>
  ({ event: { key, ...mods } as KeyboardEvent, sessionId: 's1' })

afterEach(() => {
  disposers.splice(0).forEach(d => d())
})

describe('runComposerMiddleware', () => {
  it('passes the draft through untouched when nothing is registered', async () => {
    const draft = { text: 'hello' }

    expect(await runComposerMiddleware(draft)).toBe(draft)
  })

  it('chains rewrites in registry order', async () => {
    addMiddleware('b', d => ({ ...d, text: `${d.text}b` }), 20)
    addMiddleware('a', d => ({ ...d, text: `${d.text}a` }), 10)

    expect(await runComposerMiddleware({ text: 'x' })).toEqual({ text: 'xab' })
  })

  it('cancels the send when a handler returns null', async () => {
    addMiddleware('gate', () => null)
    addMiddleware('later', d => ({ ...d, text: 'never' }), 99)

    expect(await runComposerMiddleware({ text: 'x' })).toBeNull()
  })

  it('treats a throwing handler as pass-through', async () => {
    addMiddleware('boom', () => {
      throw new Error('broken plugin')
    })
    addMiddleware('after', d => ({ ...d, text: `${d.text}!` }), 99)

    expect(await runComposerMiddleware({ text: 'x' })).toEqual({ text: 'x!' })
  })

  it('supports async handlers', async () => {
    addMiddleware('async', async d => ({ ...d, text: d.text.toUpperCase() }))

    expect(await runComposerMiddleware({ text: 'quiet' })).toEqual({ text: 'QUIET' })
  })
})

describe('runComposerKeydown', () => {
  it('reports unclaimed when nothing is registered', () => {
    expect(runComposerKeydown(keydown())).toBe(false)
  })

  it('hands the event and session id to the handler', () => {
    const seen: Array<{ key: string; metaKey?: boolean; sessionId: null | string }> = []

    addKeydown('spy', ctx => {
      seen.push({ key: ctx.event.key, metaKey: ctx.event.metaKey, sessionId: ctx.sessionId })

      return false
    })

    expect(runComposerKeydown(keydown('Enter', { metaKey: true }))).toBe(false)
    expect(seen).toEqual([{ key: 'Enter', metaKey: true, sessionId: 's1' }])
  })

  it('stops at the first handler that claims the key', () => {
    const later = vi.fn(() => true)

    addKeydown('claim', () => true, 10)
    addKeydown('later', later, 20)

    expect(runComposerKeydown(keydown())).toBe(true)
    expect(later).not.toHaveBeenCalled()
  })

  it('treats a throwing handler as pass-through', () => {
    addKeydown(
      'boom',
      () => {
        throw new Error('broken plugin')
      },
      10
    )
    addKeydown('after', () => true, 20)

    expect(runComposerKeydown(keydown())).toBe(true)
  })
})

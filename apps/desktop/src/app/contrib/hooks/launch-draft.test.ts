import { describe, expect, it, vi } from 'vitest'

import { openLaunchDraft } from './launch-draft'

function deps(existing = '') {
  let draft = existing

  return {
    inserted: [] as string[],
    notices: [] as { kind?: string; title?: string }[],
    get draft() {
      return draft
    },
    make() {
      return {
        draft: () => draft,
        freshChat: vi.fn(async () => {}),
        focus: vi.fn(),
        insert: async (text: string) => {
          this.inserted.push(text)
          draft = text

          return true
        },
        notify: (n: { kind?: string; title?: string }) => {
          this.notices.push(n)

          return ''
        },
        t: (key: string, ...args: unknown[]) => [key, ...args].join('|')
      }
    }
  }
}

describe('openLaunchDraft', () => {
  it('puts the literal text in a new chat unsent and names its source', async () => {
    const d = deps()
    const text = "/home/u/main.c:3: error: expected ';' <b>&amp; $(x)"
    await openLaunchDraft({ ok: true, source: 'My Editor', text }, d.make())

    expect(d.inserted).toEqual([text])
    expect(d.notices).toEqual([expect.objectContaining({ kind: 'info', title: 'launchDraft.openedTitle|My Editor' })])
  })

  it('never replaces unsent text already in the composer', async () => {
    const d = deps('my own words')
    await openLaunchDraft({ ok: true, source: 'My Editor', text: 'error' }, d.make())

    expect(d.inserted).toEqual([])
    expect(d.draft).toBe('my own words')
    expect(d.notices[0]).toMatchObject({ kind: 'warning', title: 'launchDraft.keptTitle' })
  })
})

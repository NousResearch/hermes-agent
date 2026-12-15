// @vitest-environment jsdom

import { describe, expect, it } from 'vitest'

import { composeKeptAppDocument, KEPT_APP_MESSAGE, OFFLINE_POLICY, readKeptAppEntries } from './kept-app-document'

const PAGE_SCRIPT = `
  const saved = JSON.parse(localStorage.getItem('books') || '[]')
  saved.push('Dune')
  localStorage.setItem('books', JSON.stringify(saved))
  window.seen = saved`

const TRACKER = `<!doctype html><html><head><script>${PAGE_SCRIPT}</script></head><body></body></html>`

const scripts = (html: string) => [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match => match[1]!)

/** Run the composed document's scripts in order against one global, the way the frame would. */
function run(html: string) {
  const posted: unknown[] = []
  const win: Record<string, unknown> = {}
  const parent = { postMessage: (data: unknown) => posted.push(data) }

  for (const body of scripts(html)) {
    new Function('window', 'parent', `with (window) {${body}}`)(win, parent)
  }

  return { posted, win: win as { localStorage: Storage; seen?: string[] } }
}

describe('composeKeptAppDocument', () => {
  it('runs the page against its saved entries and posts each change of a stateful app', () => {
    const html = composeKeptAppDocument(TRACKER, {
      channel: 'c1',
      entries: { books: '["Emma"]' },
      network: true,
      stateful: true
    })

    const { posted, win } = run(html)

    expect(win.seen).toEqual(['Emma', 'Dune'])
    expect(posted).toEqual([{ channel: 'c1', entries: { books: '["Emma","Dune"]' }, type: KEPT_APP_MESSAGE }])
  })

  it('keeps a static app’s changes to the open and posts nothing', () => {
    const { posted, win } = run(
      composeKeptAppDocument(TRACKER, { channel: 'c1', entries: {}, network: true, stateful: false })
    )

    expect(win.seen).toEqual(['Dune'])
    expect(posted).toEqual([])
  })

  it('puts the offline policy ahead of the page’s first script only when internet is declined', () => {
    const offline = composeKeptAppDocument(TRACKER, { channel: 'c', entries: {}, network: false, stateful: false })
    const online = composeKeptAppDocument(TRACKER, { channel: 'c', entries: {}, network: true, stateful: false })
    const policyAt = offline.indexOf(OFFLINE_POLICY)

    expect(policyAt).toBeGreaterThan(0)
    expect(policyAt).toBeLessThan(offline.indexOf("localStorage.getItem('books')"))
    expect(online).not.toContain('Content-Security-Policy')
  })

  it('enforces the offline policy before any page markup, even a commented-out head', () => {
    const page = `<!doctype html><!-- <head> --><script>fetch('https://example.com/')</script><p>hi</p>`
    const html = composeKeptAppDocument(page, { channel: 'c', entries: {}, network: false, stateful: false })
    const doc = new DOMParser().parseFromString(html, 'text/html')
    const first = doc.head.firstElementChild

    expect(first?.getAttribute('http-equiv')).toBe('Content-Security-Policy')
    expect(first?.getAttribute('content')).toBe(OFFLINE_POLICY)
    // The policy and the storage stand-in precede every byte the page brought.
    expect(html.indexOf(OFFLINE_POLICY)).toBeLessThan(html.indexOf('<!-- <head>'))
    const pageScript = [...doc.scripts].findIndex(script => script.textContent?.includes('fetch('))
    expect(pageScript).toBeGreaterThan(0)
  })

  it('saves and reads entries written as named localStorage properties', () => {
    const page = `<script>
      var saved = JSON.parse(localStorage.books || '[]'); saved.push('Dune');
      localStorage.books = JSON.stringify(saved); window.seen = localStorage['books'];
      window.keys = Object.keys(localStorage); delete localStorage.gone; window.hasGone = 'gone' in localStorage
    </script>`
    const html = composeKeptAppDocument(page, {
      channel: 'c',
      entries: { books: '["Emma"]', gone: 'x' },
      network: true,
      stateful: true
    })
    const { posted, win } = run(html)
    const w = win as unknown as { hasGone: boolean; keys: string[]; seen: string }

    expect(w.seen).toBe('["Emma","Dune"]')
    expect(w.keys).toEqual(['books', 'gone'])
    expect(w.hasGone).toBe(false)
    expect(posted.at(-1)).toEqual({ channel: 'c', entries: { books: '["Emma","Dune"]' }, type: KEPT_APP_MESSAGE })
    expect(win.localStorage.getItem('books')).toBe('["Emma","Dune"]')
  })

  it('keeps a saved entry holding a script end tag inside the seed', () => {
    const note = '</script><script>window.pwned = 1</script>'
    const html = composeKeptAppDocument('<p>x</p>', { channel: 'c', entries: { note }, network: true, stateful: true })
    const { win } = run(html)

    expect(scripts(html)).toHaveLength(1)
    expect(win.localStorage.getItem('note')).toBe(note)
  })
})

describe('readKeptAppEntries', () => {
  it('accepts only this frame’s channel and text values', () => {
    const entries = { a: '1' }

    expect(readKeptAppEntries({ channel: 'c', entries, type: KEPT_APP_MESSAGE }, 'c')).toEqual(entries)
    expect(readKeptAppEntries({ channel: 'other', entries, type: KEPT_APP_MESSAGE }, 'c')).toBeNull()
    expect(readKeptAppEntries({ channel: 'c', entries: { a: 1 }, type: KEPT_APP_MESSAGE }, 'c')).toBeNull()
    expect(readKeptAppEntries({ channel: 'c', entries, type: 'other' }, 'c')).toBeNull()
  })
})

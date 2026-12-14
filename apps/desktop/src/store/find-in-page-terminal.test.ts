// @vitest-environment jsdom
import { Terminal } from '@xterm/xterm'
import { afterEach, describe, expect, it } from 'vitest'

import { attachTerminalSearch } from '@/app/right-sidebar/terminal/terminal-search'

import { $findInPage, closeFindBar, findNext, openFindBar, setFindQuery } from './find-in-page'

const cleanups: Array<() => void> = []

// jsdom lacks matchMedia, which xterm's open() reads for DPR changes.
window.matchMedia ??= (query: string) =>
  ({
    addEventListener: () => {},
    addListener: () => {},
    matches: false,
    media: query,
    removeEventListener: () => {},
    removeListener: () => {}
  }) as unknown as MediaQueryList

afterEach(() => {
  closeFindBar()
  cleanups.splice(0).forEach(run => run())
  document.body.innerHTML = ''
})

function plantChat(text: string): HTMLElement {
  const chat = document.createElement('div')
  chat.setAttribute('data-chat-surface', '')
  chat.textContent = text
  document.body.appendChild(chat)

  return chat
}

// A real xterm opened into a host; focus lands on xterm's own helper textarea,
// exactly where it sits while the user types in the terminal.
async function plantTerminal(lines: string[]): Promise<HTMLTextAreaElement> {
  const host = document.createElement('div')
  document.body.appendChild(host)

  const term = new Terminal({ allowProposedApi: true, cols: 40, rows: 10 })
  term.open(host)
  await new Promise<void>(resolve => term.write(lines.join('\r\n'), resolve))
  const input = term.textarea!
  const detach = attachTerminalSearch(term, host)
  cleanups.push(() => {
    detach()
    term.dispose()
  })

  return input
}

describe('find bar over a focused terminal', () => {
  it('counts and steps through matches in the terminal scrollback, not the chat', async () => {
    const chat = plantChat('needle in the chat')
    const input = await plantTerminal(['$ grep needle log', 'first needle', 'second needle'])
    input.focus()

    openFindBar()
    await setFindQuery('needle')

    // Three hits in the terminal; typing lands on the most recent one.
    expect($findInPage.get()).toMatchObject({ matchCount: 3, matchOrdinal: 3 })
    expect(chat.querySelector('mark')).toBeNull()

    findNext()
    expect($findInPage.get()).toMatchObject({ matchCount: 3, matchOrdinal: 1 })
  })

  it('keeps searching the chat when focus is outside every terminal', async () => {
    const chat = plantChat('needle in the chat')
    await plantTerminal(['needle', 'needle'])

    openFindBar()
    await setFindQuery('needle')

    expect($findInPage.get()).toMatchObject({ matchCount: 1, matchOrdinal: 1 })
    expect(chat.querySelector('mark')).not.toBeNull()
  })
})

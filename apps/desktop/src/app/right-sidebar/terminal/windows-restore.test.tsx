import { act, cleanup, render, waitFor } from '@testing-library/react'
import type * as Xterm from '@xterm/xterm'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as TerminalFont from './terminal-font'
import { $terminals, createTerminal, updateTerminalReviveBuffer } from './terminals'
import { useTerminalSession } from './use-terminal-session'

// The real hook, snapshot store and xterm; only drawing and the PTY are stand-ins.
const live = vi.hoisted(() => ({ term: null as null | Xterm.Terminal }))

vi.mock('@xterm/xterm', async importActual => {
  const actual = await importActual<typeof Xterm>()

  return {
    ...actual,
    Terminal: class extends actual.Terminal {
      constructor(options?: ConstructorParameters<typeof actual.Terminal>[0]) {
        super(options)
        live.term = this
      }
    }
  }
})
vi.mock('@xterm/addon-webgl', () => ({ WebglAddon: class {} }))
vi.mock('./terminal-font', async importActual => ({
  ...(await importActual<typeof TerminalFont>()),
  prepareTerminalFontFamily: async () => 'monospace',
  scaledTerminalFontSize: () => 11
}))
vi.mock('@/themes/context', () => ({ useTheme: () => ({ renderedMode: 'dark', theme: {}, themeName: 'test' }) }))

const PROMPT = 'PS C:\\work> '
const TITLE = '\x1b]0;pwsh.exe\x07\x1b[?25h'
const MODES = '\x1b[?9001h\x1b[?1004h'

const ED2 = '\x1b[H\x1b[2J'
const CLEAR = `${ED2}\x1b[3J`
const GREETING = 'Welcome to build-01'

// What a console or an SSH host sends ahead of the first prompt. With an inherited
// cursor ConPTY asks where the cursor is and paints from there; without, it clears.
const BOOT: Record<string, string[]> = {
  'clears and homes': [`${MODES}\x1b[?25l\x1b[2J\x1b[m\x1b[H${TITLE}`, PROMPT],
  'clears, repaints blank rows and homes': [
    `${MODES}\x1b[?25l\x1b[2J\x1b[m\x1b[H${'\r\n'.repeat(23)}\x1b[H${TITLE}${PROMPT}`
  ],
  'inherits the cursor': ['\x1b[6n', `${MODES}\x1b[?25l\x1b[m${TITLE}`, PROMPT],
  'greets, asks for the cursor, then clears': [`${GREETING}\r\n`, '\x1b[6n', ED2, PROMPT],
  'greets, then runs clear': [`${GREETING}\r\n`, CLEAR, PROMPT]
}

function Harness({ id }: { id: string }) {
  const { hostRef } = useTerminalSession({
    active: false,
    cwd: '/work',
    id,
    onAddSelectionToChat: () => {},
    reviveBuffer: $terminals.get().find(tab => tab.id === id)?.reviveBuffer
  })

  return <div data-testid="host" ref={hostRef} />
}

beforeEach(() => {
  localStorage.clear()
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Win32')
  vi.spyOn(Element.prototype, 'clientWidth', 'get').mockReturnValue(640)
  vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(480)
  vi.stubGlobal('matchMedia', () => ({
    addEventListener() {},
    addListener() {},
    removeEventListener() {},
    removeListener() {}
  }))
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(window, 'hermesDesktop')
  $terminals.set([])
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

const allRows = () => {
  const buffer = live.term!.buffer.active

  return Array.from({ length: buffer.length }, (_, y) => buffer.getLine(y)?.translateToString(true) ?? '')
}

// Mounts the tab as a restart does and hands back its shell.
async function restart(id: string) {
  let output: (data: string) => void = () => {}
  const write = vi.fn(async () => true)
  Object.assign(window, {
    hermesDesktop: {
      terminal: {
        attach: async () => true,
        cwd: async () => null,
        dispose: async () => true,
        onData: (_id: string, callback: typeof output) => {
          output = callback

          return () => {}
        },
        onExit: () => () => {},
        resize: async () => true,
        start: async () => ({ id: 'pty', shell: 'pwsh.exe' }),
        write
      }
    }
  })
  const view = render(<Harness id={id} />)
  await waitFor(() => expect(output.length).toBe(2))
  const flush = () => act(() => new Promise<void>(resolve => live.term!.write('', resolve)))

  const send = async (data: string) => {
    act(() => output(data))
    await flush()
  }

  const boot = async (chunks: string[]) => {
    for (const chunk of chunks) {
      await send(chunk)

      if (chunk === '\x1b[6n') {
        // xterm's own reply is not the user typing.
        expect(write).toHaveBeenCalledWith('pty', expect.stringMatching(/\[\d+;\d+R$/))
      }
    }
  }

  const type = async () => {
    act(() => void view.getByTestId('host').dispatchEvent(new Event('beforeinput')))
    await flush()
  }

  return { boot, send, type, unmount: view.unmount }
}

const savedRows = (id: string) => ($terminals.get().find(tab => tab.id === id)?.reviveBuffer ?? '').split('\r\n')

// 224 rows are all a 24-row screen saves: 200 of scrollback and the screen.
it.each(Object.entries(BOOT).flatMap(([console_, boot]) => [40, 220].map(rows => [console_, rows, boot] as const)))(
  'keeps the whole history through several Windows restarts when the console %s, %i rows (#175941)',
  async (console_, count, boot) => {
    const expected = Array.from({ length: count }, (_, n) => `row ${n + 1}`)
    const id = createTerminal('/work')
    updateTerminalReviveBuffer(id, expected.join('\r\n'))

    for (const round of [1, 2, 3]) {
      const shell = await restart(id)
      const before = savedRows(id)
      await shell.boot(boot)

      if (boot[0].startsWith(GREETING)) {
        expected.push(GREETING)
      }

      // Restored above the prompt, whole, with no blank row in between.
      expect(allRows().slice(0, expected.length + 1)).toEqual([...expected, PROMPT])
      expect(savedRows(id)).toEqual(before)

      if (console_ === 'inherits the cursor') {
        expect(allRows().slice(live.term!.buffer.active.baseY)).toContain(expected.at(-1))
      }

      // The first command saves the tab again.
      await shell.type()
      await shell.send(`echo ${round}\r\nsaid ${round}\r\n${PROMPT}`)
      expected.push(`${PROMPT}echo ${round}`, `said ${round}`)
      await waitFor(() => expect(savedRows(id)).toContain(`said ${round}`), { timeout: 3000 })
      // Only rows past the cap go, and the prompt takes one of the 224.
      expected.splice(0, expected.length - 223)
      expect(savedRows(id)).toEqual(expected)
      shell.unmount()
    }
  }
)

it.each([
  ['Win32', 'after the first key', true],
  ['Linux x86_64', 'at once', false],
  ['MacIntel', 'at once', false]
])('on %s a clear erases the screen and the scrollback %s (#175941)', async (platform, _when, typed) => {
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue(platform)
  const id = createTerminal('/work')
  updateTerminalReviveBuffer(id, Array.from({ length: 40 }, (_, n) => `row ${n + 1}`).join('\r\n'))
  const shell = await restart(id)
  await shell.boot([PROMPT])

  if (typed) {
    await shell.type()
  }

  await shell.send(ED2)
  // cls keeps what had already scrolled away and nothing that was on screen.
  expect(allRows().filter(Boolean)).toEqual(Array.from({ length: 17 }, (_, n) => `row ${n + 1}`))
  await shell.send(`${CLEAR}${PROMPT}`)
  expect(allRows().filter(Boolean)).toEqual([PROMPT])
})

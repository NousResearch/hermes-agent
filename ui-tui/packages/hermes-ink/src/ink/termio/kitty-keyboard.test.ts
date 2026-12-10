import { beforeEach, describe, expect, it, vi } from 'vitest'

type Ledger = typeof import('./kitty-keyboard.js')

const STACK_OPS = new RegExp(`${String.fromCharCode(27)}\\[(?:(>)\\d*u|<(\\d*)u|\\?1049([hl]))`, 'g')

// A terminal stand-in with kitty's rule: one keyboard-mode stack per screen,
// counting only what was pushed before this program started (`preexisting`).
function terminal() {
  const stacks = { alt: 0, main: 1 }
  let alt = false
  let lostPreexisting = 0

  const feed = (bytes: string) => {
    for (const m of bytes.matchAll(STACK_OPS)) {
      const s = alt ? 'alt' : 'main'

      if (m[1]) {
        stacks[s]++
      } else if (m[3]) {
        alt = m[3] === 'h'

        if (alt) {
          stacks.alt = 0
        }
      } else {
        for (let n = Number(m[2] || 1); n > 0; n--) {
          if (s === 'main' && stacks.main === 1) {
            lostPreexisting++
          }

          stacks[s] = Math.max(0, stacks[s] - 1)
        }
      }
    }
  }

  return { feed, lostPreexisting: () => lostPreexisting, stacks }
}

describe('kitty keyboard stack ledger', () => {
  let k: Ledger

  beforeEach(async () => {
    vi.resetModules()
    k = await import('./kitty-keyboard.js')
  })

  it('never pops the mode the shell set before launch, across alt-screen and editor round-trips', () => {
    const t = terminal()

    // Startup reset, fullscreen alt screen, raw-mode push, two stdin-gap reasserts.
    t.feed(k.popAll())
    k.enterAlt()
    t.feed('\x1b[?1049h' + k.push())
    t.feed(k.reassert(false) + k.reassert(false))
    // Editor handoff and back, fullscreen and inline.
    t.feed(k.handoff(true) + k.resume(true) + k.reassert(false))
    // Exit: AlternateScreen unmount, raw-mode pop, unmount backstop, exit backstop.
    t.feed(k.leaveAlt() + '\x1b[?1049l')
    t.feed(k.pop() + k.popAll())
    t.feed(k.leaveAlt() + '\x1b[?1049l' + k.popAll())
    // An inline (main-screen) session with an editor handoff.
    t.feed(k.push() + k.handoff(false) + '\x1b[?1049h' + k.resume(false) + k.reassert(false) + k.pop() + k.popAll())

    expect(t.lostPreexisting()).toBe(0)
    expect(t.stacks.main).toBe(1)
  })
})

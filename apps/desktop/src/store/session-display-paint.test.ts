// @vitest-environment jsdom
import { atom, type WritableAtom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { holdSessionSwitching } from '@/components/assistant-ui/thread/session-switching'
import { createClientSessionState } from '@/lib/chat-runtime'

const focus = vi.hoisted(() => ({ isTile: null as unknown, storedId: null as unknown }))

vi.mock('./session-focus', () => {
  focus.storedId = atom<null | string>(null)
  focus.isTile = atom(false)

  return {
    $focusedSessionIsTile: focus.isTile,
    $focusedStoredSessionId: focus.storedId,
    TILE_PANE_PREFIX: 'session-tile:'
  }
})

vi.mock('@/hermes', () => ({ setApiRequestProfile: () => {}, setSessionUnreadRemote: vi.fn() }))

import { $activeSessionId, $sessions } from './session'
import { $chatViewCover, whenSessionDisplayed } from './session-display'
import { $sessionStates, $sessionTiles, publishSessionState } from './session-states'

const focused = () => focus.storedId as WritableAtom<null | string>
// A frame, then the task after its paint: whatever the receipt waits on has had its chance.
const painted = () => new Promise<void>(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)))

// The main pane's chat surface showing `a`'s rows, with the transcript viewport the switch mask hides.
function mountMainSurface() {
  const surface = document.createElement('div')
  surface.setAttribute('data-chat-surface', '')
  surface.setAttribute('data-session-anchor', 'workspace')
  surface.setAttribute('data-session-transcript', 'a')
  const viewport = document.createElement('div')
  viewport.setAttribute('data-slot', 'aui_thread-viewport')
  surface.append(viewport)
  document.body.append(surface)

  return { surface, viewport }
}

beforeEach(() => {
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
  $chatViewCover.set('none')
  $sessions.set([])
  $sessionTiles.set([])
  $sessionStates.set({})
  ;(focus.isTile as WritableAtom<boolean>).set(false)
  focused().set(null)
})

afterEach(() => {
  document.body.replaceChildren()
  $sessionStates.set({})
  $activeSessionId.set(null)
  vi.restoreAllMocks()
})

describe('whenSessionDisplayed: the receipt follows the first unmasked paint, not the runtime binding', () => {
  it('holds while the landed transcript is masked and fires once the frame that shows it has painted', async () => {
    const { surface, viewport } = mountMainSurface()
    const then = vi.fn()
    whenSessionDisplayed('a', then, { purpose: 'inbox', versioned: true })
    focused().set('a')
    const releaseLoad = holdSessionSwitching(viewport) // the load phase: routed, transcript not here

    publishSessionState('rt-a', createClientSessionState('a')) // resume answered: bound, rows landing
    $activeSessionId.set('rt-a')
    const releaseRestore = holdSessionSwitching(viewport) // the scroll-restore settle takes the mask
    releaseLoad()
    await painted()
    await painted()
    expect(surface.hasAttribute('data-session-switching')).toBe(true)
    expect(then).not.toHaveBeenCalled() // bound, viewed, and still hidden

    releaseRestore() // settled: the next frame shows the transcript
    expect(then).not.toHaveBeenCalled()
    await painted()
    await painted()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it('drops the waiting receipt when the person leaves before the transcript is ever shown', async () => {
    const { viewport } = mountMainSurface()
    const then = vi.fn()
    whenSessionDisplayed('a', then, { purpose: 'inbox', versioned: true })
    focused().set('a')
    const release = holdSessionSwitching(viewport)
    publishSessionState('rt-a', createClientSessionState('a'))
    $activeSessionId.set('rt-a')
    await painted()

    focused().set('b') // another chat before the settle ended
    publishSessionState('rt-b', createClientSessionState('b'))
    $activeSessionId.set('rt-b')
    release()
    await painted()
    await painted()
    expect(then).not.toHaveBeenCalled()
  })
})

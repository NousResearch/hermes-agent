import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $uiState, getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useQueue } from '../hooks/useQueue.js'

// @hermes/ink needs a built dist, so drive the hook as a plain function: each
// hook below behaves as on a component's first render.
vi.mock('react', async importOriginal => ({
  ...(await importOriginal<typeof import('react')>()),
  useCallback: <T>(fn: T) => fn,
  useEffect: () => undefined,
  useMemo: <T>(fn: () => T) => fn(),
  useRef: <T>(current: T) => ({ current }),
  useState: <T>(initial: T) => [initial, () => undefined]
}))

vi.mock('@nanostores/react', () => ({ useStore: () => getUiState() }))

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'ink-queue-retired-'))
  mkdirSync(join(root, 'profiles', '.deleted', 'coder'), { recursive: true })
})

afterEach(() => {
  resetUiState()
  vi.unstubAllEnvs()
  rmSync(root, { force: true, recursive: true })
})

it('keeps pre-session input in memory when its profile home was deleted, reporting it after the render', async () => {
  const home = join(root, 'profiles', 'coder')
  vi.stubEnv('HERMES_HOME', home)
  patchUiState({ info: null, sid: null })

  const queue = useQueue()
  queue.enqueue('typed early')
  queue.enqueue('typed second')
  patchUiState({ sid: 'live' })

  const notices: string[] = []
  const stop = $uiState.listen(state => {
    if (state.status.includes('queue kept')) {
      notices.push(state.status)
    }
  })

  try {
    // queueRef.current resolves the queue as a render would.
    expect(queue.queueRef.current.map(item => item.text)).toEqual(['typed early', 'typed second'])
    expect(queue.queueRef.current).toHaveLength(2)
    expect(notices).toEqual([]) // not during the render

    await Promise.resolve()

    expect(notices).toHaveLength(1)
    expect(notices[0]).toMatch(/^input not saved: Profile 'coder' was deleted or renamed.* queue kept$/)
    expect(queue.queueRef.current.map(item => item.text)).toEqual(['typed early', 'typed second'])
    expect(existsSync(home)).toBe(false)
  } finally {
    stop()
  }
})

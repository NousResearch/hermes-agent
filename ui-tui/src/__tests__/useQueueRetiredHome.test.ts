import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { applyQueuePlan, planQueueSlash } from '../app/queueSlash.js'
import { captureDestination } from '../app/submissionDestination.js'
import { $uiState, getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useQueue } from '../hooks/useQueue.js'
import { migratePendingInputs, savePendingInput } from '../lib/pendingInputs.js'

// @hermes/ink needs a built dist, so drive the hook as a plain function: each
// hook below behaves as on a component's first render.
vi.mock('react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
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

// Resume of the same session (a successor merge) or of any other one (pendingInputRevision is
// process-wide) rebuilds the queue from disk, where these items never landed.
async function drainUnsaved(queue: ReturnType<typeof useQueue>) {
  const home = join(root, 'profiles', 'coder')
  vi.stubEnv('HERMES_HOME', home)
  patchUiState({ info: null, sid: null })

  queue.enqueue('typed early')
  queue.enqueue('typed second')
  patchUiState({ sid: 'live' })
  expect(queue.queueRef.current).toHaveLength(2)
  await Promise.resolve()

  return home
}

const resumeElsewhere = (sid: string) => {
  const writer = join(root, 'profiles', 'writer')
  mkdirSync(writer, { recursive: true })
  migratePendingInputs({ profile: 'writer', profileHome: writer, sid, storedSid: null }, `${sid}-next`)
}

const texts = (queue: ReturnType<typeof useQueue>) => queue.queueRef.current.map(item => item.text)

it('keeps unsaved pre-session input when the same session resumes', async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)

  migratePendingInputs(captureDestination(), 'live-next')
  patchUiState({ sid: 'live-next' })

  expect(texts(queue)).toEqual(['typed early', 'typed second'])
  expect(existsSync(home)).toBe(false)
})

it('keeps unsaved pre-session input when another session resumes', async () => {
  const queue = useQueue()
  await drainUnsaved(queue)

  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['typed early', 'typed second'])
})

it('lets the disk decide once an unsaved item is saved later', async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home) // `hermes profile create coder` again
  const [, second] = queue.queueRef.current
  savePendingInput(second!) // as /queue move's restamp does
  resumeElsewhere('w1')
  expect(texts(queue)).toEqual(['typed early', 'typed second']) // the unsaved one keeps its place

  // Another client sent and removed it.
  rmSync(join(home, 'tui-pending-inputs', `${second!.submissionId}.json`))
  resumeElsewhere('w2')

  expect(texts(queue)).toEqual(['typed early'])
})

it('lets the disk decide once dequeue or prependQ saves an unsaved item', async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home)
  const [early, second] = queue.queueRef.current
  expect(queue.dequeue()).toBe(early)
  queue.prependQ(second!)
  rmSync(join(home, 'tui-pending-inputs'), { force: true, recursive: true })

  resumeElsewhere('w1')

  expect(texts(queue)).toEqual([])
})

// /queue edit and /queue move save through savePendingInput directly, outside useQueue.
function slash(queue: ReturnType<typeof useQueue>, command: string) {
  const plan = planQueueSlash(command, command)

  if (plan.kind === 'enqueue') {
    throw new Error(`not a queue management command: ${command}`)
  }

  return applyQueuePlan(plan, {
    items: queue.queueRef.current,
    refresh: () => undefined,
    removeAt: index => queue.removeQ(index),
    rows: queue.queuedDisplay
  })
}

it.each([
  ['/queue move 2 1', 'typed second'],
  ['/queue edit 2 rewritten', 'rewritten']
])('drops an unsaved item that %s saved once another client removes its record', async (command, saved) => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home) // `hermes profile create coder` again
  const [, second] = queue.queueRef.current

  slash(queue, command)
  expect(texts(queue)).toContain(saved)

  // Another client sent and removed it before any rebuild here saw its record.
  rmSync(join(home, 'tui-pending-inputs', `${second!.submissionId}.json`))
  resumeElsewhere('w1')

  expect(texts(queue)).not.toContain(saved)
})

it('forgets an unsaved id once /queue rm removes the item', async () => {
  const queue = useQueue()
  await drainUnsaved(queue)
  const [early] = queue.queueRef.current

  slash(queue, '/queue rm 1')
  expect(texts(queue)).toEqual(['typed second'])

  // Were the id still unsaved, a rebuild handed the item back would resurrect it.
  queue.queueRef.current.push(early!)
  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['typed second'])
})

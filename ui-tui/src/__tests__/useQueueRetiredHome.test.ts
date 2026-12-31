import { existsSync, fsyncSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync } from 'node:fs'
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

// Lets a test fail one save before (renameSync) or after (fsyncSync) its rename publishes the
// record, or fail one record removal (rmSync).
vi.mock('node:fs', async importOriginal => {
  const fs = await importOriginal<{
    fsyncSync: typeof fsyncSync
    renameSync: typeof renameSync
    rmSync: typeof rmSync
  }>()

  return { ...fs, fsyncSync: vi.fn(fs.fsyncSync), renameSync: vi.fn(fs.renameSync), rmSync: vi.fn(fs.rmSync) }
})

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

it("keeps another client's /queue move order while an unsaved row is held", async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home)
  const destination = captureDestination()
  const at = Date.now() + 10_000
  const id = (n: string) => `00000000-0000-4000-8000-00000000000${n}` // a record name is a UUID
  const a = { createdAt: at + 1, destination, display: 'a', submissionId: id('a'), text: 'a' }
  const b = { ...a, createdAt: at + 2, display: 'b', submissionId: id('b'), text: 'b' }
  savePendingInput(a)
  savePendingInput(b)
  resumeElsewhere('w1')
  expect(texts(queue)).toEqual(['typed early', 'typed second', 'a', 'b']) // a render reuses these rows

  // Another client's /queue move 4 3 restamps b ahead of a.
  savePendingInput({ ...b, createdAt: at + 3 })
  savePendingInput({ ...a, createdAt: at + 4 })
  resumeElsewhere('w2')

  expect(texts(queue)).toEqual(['typed early', 'typed second', 'b', 'a'])
})

it("places an unsaved row by the records' stamps, not this client's stale copies", async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home)
  const destination = captureDestination()
  const at = Date.now() + 10_000
  const id = (n: string) => `00000000-0000-4000-8000-00000000000${n}`
  const a = { createdAt: at + 1, destination, display: 'a', submissionId: id('a'), text: 'a' }
  const b = { ...a, createdAt: at + 2, display: 'b', submissionId: id('b'), text: 'b' }
  savePendingInput(a)
  savePendingInput(b)
  resumeElsewhere('w1')
  queue.queueRef.current[1]!.createdAt = at + 3 // typed after a and b, before the restamp below

  // Another client's /queue move restamps b and a past the unsaved row.
  savePendingInput({ ...b, createdAt: at + 5 })
  savePendingInput({ ...a, createdAt: at + 6 })
  resumeElsewhere('w2')

  expect(texts(queue)).toEqual(['typed early', 'typed second', 'b', 'a'])
})

it('keeps a newer unsaved item after an older one the disk holds', async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home) // `hermes profile create coder` again
  const [early] = queue.queueRef.current
  savePendingInput(early!)

  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['typed early', 'typed second'])
})

it.skipIf(process.platform === 'win32')(
  'honors removal after publishing a row whose directory sync failed',
  async () => {
    const home = join(root, 'live')
    vi.stubEnv('HERMES_HOME', home)
    patchUiState({ info: null, sid: null })
    const queue = useQueue()
    queue.enqueue('published')
    patchUiState({ sid: 'live' })
    vi.mocked(fsyncSync).mockImplementationOnce(() => {
      throw new Error('directory sync failed')
    })
    const [item] = queue.queueRef.current
    await Promise.resolve()
    expect(getUiState().status).toMatch(/directory sync failed/) // still reported
    rmSync(join(home, 'tui-pending-inputs', `${item!.submissionId}.json`))
    resumeElsewhere('w1')
    expect(texts(queue)).toEqual([])
  }
)

it('keeps pre-session input in memory when its rename fails', async () => {
  const home = join(root, 'live')
  vi.stubEnv('HERMES_HOME', home)
  patchUiState({ info: null, sid: null })
  const queue = useQueue()
  queue.enqueue('unpublished')
  patchUiState({ sid: 'live' })
  vi.mocked(renameSync).mockImplementationOnce(() => {
    throw new Error('rename failed')
  })
  expect(texts(queue)).toEqual(['unpublished'])
  await Promise.resolve()
  resumeElsewhere('w1')
  expect(texts(queue)).toEqual(['unpublished'])
})

it.skipIf(process.platform === 'win32')(
  'keeps the original when a composer edit unlinks it but directory sync fails',
  () => {
    vi.stubEnv('HERMES_HOME', join(root, 'live'))
    patchUiState({ info: null, sid: 'live' })
    const queue = useQueue()
    queue.enqueue('original')
    vi.mocked(fsyncSync).mockImplementationOnce(() => {
      throw new Error('directory sync failed')
    })

    expect(() => queue.takeQ(0, 'edited')).toThrow(/directory sync failed/)
    resumeElsewhere('w1')
    expect(texts(queue)).toEqual(['original'])
  }
)

it('keeps an unsaved row in place when a composer edit cannot save its replacement', async () => {
  const queue = useQueue()
  await drainUnsaved(queue)

  expect(() => queue.takeQ(1, 'second edited')).toThrow(/deleted or renamed/) // the composer keeps the draft
  expect(texts(queue)).toEqual(['typed early', 'typed second'])
  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['typed early', 'typed second'])
})

it('replaces an unsaved row once a composer edit saves its replacement', async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home)

  const edited = queue.takeQ(1, 'second edited')
  expect(queue.queueRef.current[1]).toBe(edited)
  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['typed early', 'second edited'])
})

it("removes a saved row's record once a composer edit saves its replacement", () => {
  vi.stubEnv('HERMES_HOME', join(root, 'live'))
  patchUiState({ info: null, sid: 'live' })
  const queue = useQueue()
  queue.enqueue('original')

  expect(queue.takeQ(0, 'edited')).toMatchObject({ text: 'edited' })
  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['edited'])
})

it.skipIf(process.platform === 'win32')(
  'keeps only the replacement, unconfirmed, when a composer edit publishes it but the directory sync fails',
  () => {
    vi.stubEnv('HERMES_HOME', join(root, 'live'))
    patchUiState({ info: null, sid: 'live' })
    const queue = useQueue()
    queue.enqueue('original')

    vi.mocked(fsyncSync)
      .mockImplementationOnce(() => undefined) // removing the original's record
      .mockImplementationOnce(() => {
        throw new Error('directory sync failed') // publishing the replacement
      })
    expect(() => queue.takeQ(0, 'edited')).toThrow(/directory sync failed/) // the composer keeps the draft
    resumeElsewhere('w1')

    expect(texts(queue)).toEqual(['edited'])
    expect(queue.dequeue()).toBeUndefined() // like a cold load, it waits for an explicit retry
    expect(queue.dequeue(true)).toMatchObject({ text: 'edited' })
  }
)

it("keeps a saved row and sends nothing when a composer edit cannot remove the original's record", () => {
  vi.stubEnv('HERMES_HOME', join(root, 'live'))
  patchUiState({ info: null, sid: 'live' })
  const queue = useQueue()
  queue.enqueue('original')

  vi.mocked(rmSync).mockImplementationOnce(() => {
    throw Object.assign(new Error('EACCES: permission denied, unlink'), { code: 'EACCES' })
  })
  expect(() => queue.takeQ(0, 'edited')).toThrow(/EACCES/) // the composer keeps the draft
  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['original'])
  expect(readdirSync(join(root, 'live', 'tui-pending-inputs'))).toHaveLength(1)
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

it('keeps an item unsaved when its save fails before the rename publishes it', async () => {
  const queue = useQueue()
  const home = await drainUnsaved(queue)
  mkdirSync(home)
  vi.mocked(renameSync).mockImplementationOnce(() => {
    throw new Error('rename failed')
  })

  expect(slash(queue, '/queue move 2 1')).toMatch(/queue kept$/)
  resumeElsewhere('w1')

  expect(texts(queue)).toEqual(['typed early', 'typed second'])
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

it('keeps an input in the queue, saved once, when the journal lock cannot be released after its save', () => {
  vi.stubEnv('HERMES_HOME', join(root, 'live'))
  // The home as the client resolves it (realpath): a symlinked TMPDIR spells it otherwise.
  const journal = join(captureDestination().profileHome, 'tui-pending-inputs')
  patchUiState({ info: null, sid: 'live' })
  const queue = useQueue()
  const real = vi.mocked(rmSync).getMockImplementation()!

  vi.mocked(rmSync).mockImplementationOnce((path, options) => {
    if (path === join(journal, '.lock')) {
      throw Object.assign(new Error('permission denied'), { code: 'EACCES' })
    }

    real(path, options)
  })

  expect(() => queue.enqueue('saved')).not.toThrow()
  expect(texts(queue)).toEqual(['saved'])
  expect(readdirSync(journal).filter(name => name.endsWith('.json'))).toHaveLength(1)
  expect(existsSync(join(journal, '.lock'))).toBe(true) // left behind; this client's next write takes it back

  queue.enqueue('next')
  expect(texts(queue)).toEqual(['saved', 'next'])
  expect(readdirSync(journal).filter(name => name.endsWith('.json'))).toHaveLength(2)
  expect(existsSync(join(journal, '.lock'))).toBe(false)
})

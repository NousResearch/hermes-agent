import { randomUUID } from 'node:crypto'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { applyQueuePlan } from '../app/queueSlash.js'
import { savePendingInput } from '../lib/pendingInputs.js'
import { mkdirUnderHome, retiredProfileName } from '../lib/profileHome.js'
import { writeSessionExport } from '../lib/sessionExport.js'

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'ink-profile-home-'))
  mkdirSync(join(root, 'profiles', '.deleted', 'coder'), { recursive: true })
})

afterEach(() => {
  vi.unstubAllEnvs()
  rmSync(root, { force: true, recursive: true })
})

it('refuses to recreate a deleted or renamed profile home, creating nothing', () => {
  const home = join(root, 'profiles', 'coder')

  expect(retiredProfileName(home)).toBe('coder')
  expect(() => mkdirUnderHome(join(home, 'logs'), home)).toThrow(
    expect.objectContaining({
      code: 'ENOENT',
      message: expect.stringMatching(/^Profile 'coder' was deleted or renamed/)
    })
  )
  expect(() => mkdirUnderHome(home, home)).toThrow(/deleted or renamed/)
  expect(existsSync(home)).toBe(false)
})

it('leaves a live home, a home without a record, the root home and paths outside the home alone', () => {
  const live = join(root, 'profiles', 'coder')
  mkdirSync(live)
  mkdirUnderHome(join(live, 'logs'), live)
  expect(existsSync(join(live, 'logs'))).toBe(true)

  const fresh = join(root, 'profiles', 'writer')
  expect(retiredProfileName(fresh)).toBeNull()
  mkdirUnderHome(join(fresh, 'cache', 'images'), fresh, 0o700)
  expect(existsSync(join(fresh, 'cache', 'images'))).toBe(true)

  rmSync(live, { recursive: true })
  const elsewhere = join(root, 'exports')
  mkdirUnderHome(elsewhere, live)
  mkdirUnderHome(join(root, 'profiles'), live) // the home's own parent is outside it
  expect(existsSync(elsewhere)).toBe(true)
  expect(existsSync(live)).toBe(false)

  mkdirSync(join(root, '.deleted', 'coder'), { recursive: true })
  const plain = join(root, 'coder')
  expect(retiredProfileName(plain)).toBeNull()
  mkdirUnderHome(join(plain, 'logs'), plain)
  expect(existsSync(join(plain, 'logs'))).toBe(true)

  mkdirSync(join(root, 'profiles', '.deleted', '.foo'), { recursive: true })
  const dotted = join(root, 'profiles', '.foo')
  expect(retiredProfileName(dotted)).toBeNull()
  mkdirUnderHome(join(dotted, 'logs'), dotted)
  expect(existsSync(join(dotted, 'logs'))).toBe(true)
})

it('/queue move into a deleted home keeps the queue order and says it was not saved', () => {
  const home = join(root, 'profiles', 'coder')
  const destination = { profile: 'coder', profileHome: home, sid: 'live' }
  const items = ['a', 'b', 'c'].map((text, index) => ({
    createdAt: index,
    destination,
    display: text,
    submissionId: randomUUID(),
    text
  }))
  const before = [...items]
  const refresh = vi.fn()

  const notice = applyQueuePlan(
    { from: 1, kind: 'move', to: 3 },
    { items, refresh, removeAt: () => undefined, rows: [] }
  )

  expect(notice).toMatch(/^input not saved: Profile 'coder' was deleted or renamed.* queue kept$/)
  expect(items).toEqual(before)
  expect(items.map(item => item.createdAt)).toEqual([0, 1, 2])
  expect(refresh).not.toHaveBeenCalled()
  expect(existsSync(home)).toBe(false)
})

it('keeps a queued prompt out of a deleted or renamed profile home', () => {
  const home = join(root, 'profiles', 'coder')
  const destination = { profile: 'coder', profileHome: home, sid: 'live' }

  expect(() => savePendingInput({ destination, display: 'hi', submissionId: randomUUID(), text: 'hi' })).toThrow(
    /deleted or renamed/
  )
  expect(existsSync(home)).toBe(false)
})

it('/save refuses the deleted home but still writes a file the user named outside it', () => {
  const home = join(root, 'profiles', 'coder')
  vi.stubEnv('HERMES_HOME', home)

  expect(() => writeSessionExport({ content: 'x', format: 'md' })).toThrow(/deleted or renamed/)
  expect(existsSync(home)).toBe(false)
  expect(readFileSync(writeSessionExport({ content: 'x', format: 'md' }, 'out/chat.md', root).path, 'utf8')).toBe('x')
})

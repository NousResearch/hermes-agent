// @vitest-environment jsdom
// Which chat's terminal backend a Review pane write uses: the real store, session.info handler and Electron git.
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { applyRuntimeInfo } from '@/app/session/hooks/use-session-actions/utils'
import type { ClientSessionState } from '@/app/types'
import { ConfirmHost } from '@/components/confirm-host'
import type { HermesReviewWriteOptions } from '@/global'
import { I18nProvider } from '@/i18n'
import { createClientSessionState } from '@/lib/chat-runtime'

import { $connectionsRegistry } from './connection-registry-state'
import { disposeSecondariesForConnection } from './gateway'
import {
  $reviewScope,
  $reviewScopeCwd,
  $reviewScopeTarget,
  commitChanges,
  confirmRevert,
  createOrOpenPr,
  openReviewFor,
  pushChanges,
  requestRevert,
  revealReview,
  reviewRepoCwd,
  stageReviewFile,
  unstageReviewFile
} from './review'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $terminalBackend,
  forgetSessionOwnerHintsForConnection,
  setCurrentCwd,
  setSessionOwnerHint,
  setWorkspaceCwdOwner
} from './session'
import {
  $sessionStates,
  $sessionTiles,
  clearAllSessionStates,
  publishSessionState,
  reconcileBusyStatesOnReconnect,
  recordSessionEventScope
} from './session-states'

// By path: this project's stricter type check does not cover electron/.
const { reviewCommit } = await vi.importActual<{ reviewCommit: (...args: unknown[]) => Promise<{ ok: boolean }> }>(
  '../../electron/git-review-ops'
)

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'review-chat-'))
const sent: HermesReviewWriteOptions[] = []
let stream: ReturnType<typeof renderMessageStream>

/** A repository with a change to commit and a hook that leaves a mark. */
function repo(): string {
  const dir = fs.mkdtempSync(path.join(root, 'repo-'))
  const git = (...args: string[]) => execFileSync('git', args, { cwd: dir, stdio: 'pipe' })

  git('init', '-q', '-b', 'main')
  git('config', 'user.name', 't')
  git('config', 'user.email', 't@example.com')
  fs.writeFileSync(path.join(dir, 'a'), 'a')
  git('add', '.')
  git('commit', '-qm', 'a')
  fs.writeFileSync(path.join(dir, 'a'), 'b')
  fs.writeFileSync(path.join(dir, '.git/hooks/pre-commit'), '#!/bin/sh\ntouch .git/ran\n', { mode: 0o755 })

  return dir
}

const ran = (dir: string) => fs.existsSync(path.join(dir, '.git/ran'))

function update(id: string, updater: (state: ClientSessionState) => ClientSessionState, stored?: null | string) {
  const state = $sessionStates.get()[id] ?? createClientSessionState()
  const next = updater(stored === undefined ? state : { ...state, storedSessionId: stored })

  publishSessionState(id, next)

  return next
}

/** A gateway's session.info, as it arrives for a chat that already has its stored id. */
function info(id: string, cwd: string, terminal_backend?: string) {
  const stored = id.replace('-rt', '')

  update(id, state => state, stored)
  act(() =>
    stream.handleEvent({
      payload: { cwd, stored_session_id: stored, ...(terminal_backend === undefined ? {} : { terminal_backend }) },
      session_id: id,
      type: 'session.info'
    } as never)
  )
}

function select(id: string) {
  $selectedStoredSessionId.set(id.replace('-rt', ''))
  $activeSessionId.set(id)
}

/** Commit from the pane: whether it asked (then cancelled), and what git was told. */
async function commit(): Promise<{ asked: boolean; backend?: string }> {
  sent.length = 0

  let settled = false
  const done = commitChanges('m').finally(() => (settled = true))

  await waitFor(() => expect(settled || screen.queryByRole('dialog')).toBeTruthy(), { timeout: 10_000 })

  const asked = !settled

  if (asked) {
    screen.getByRole('button', { name: 'Cancel' }).click()
  }

  await act(async () => void (await done))

  return { asked, backend: sent[0].backend }
}

beforeEach(() => {
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
    api: () => Promise.reject(new Error('timeout')),
    git: {
      repoStatus: async () => null,
      review: {
        commit: (cwd: string, message: string, push: boolean, options: HermesReviewWriteOptions) => {
          sent.push(options)

          return reviewCommit(cwd, message, push, 'git', options)
        },
        diff: async () => '',
        list: async () => ({ files: [] }),
        shipInfo: async () => ({ ghReady: false, pr: null })
      }
    },
    openExternal: vi.fn()
  }
  $reviewScope.set('uncommitted')
  select('m-rt')
  render(
    <I18nProvider>
      <ConfirmHost />
    </I18nProvider>
  )
  stream = renderMessageStream('m-rt', { updateSessionState: update as never })
})

afterEach(() => {
  cleanup()
  $sessionTiles.set([])
  clearAllSessionStates()
  $connectionsRegistry.set(null)
  $terminalBackend.set('')
  $connection.set(null)
  $reviewScopeCwd.set(null)
  $reviewScopeTarget.set('main')
  setWorkspaceCwdOwner(null)
  setCurrentCwd('')
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('the chat whose repository the Review pane shows', () => {
  it('commits a local chat with its hooks and no question, and asks for a sandboxed one', async () => {
    const dir = repo()

    info('m-rt', dir, 'local')
    openReviewFor('main')
    expect(await commit()).toEqual({ asked: false, backend: 'local' })
    expect(ran(dir)).toBe(true)

    const boxed = repo()

    info('m-rt', boxed, 'docker')
    expect(reviewRepoCwd()).toBe(boxed)
    expect(await commit()).toEqual({ asked: true, backend: 'docker' })
    expect(ran(boxed)).toBe(false)
  })

  it.each([
    ['docker', 'local', true],
    ['local', 'docker', false]
  ])('a %s split tile next to a %s main chat uses its own backend', async (tile, main, asked) => {
    const dir = repo()

    info('m-rt', repo(), main)
    $sessionTiles.set([{ runtimeId: 't-rt', storedSessionId: 't' }] as never)
    info('t-rt', dir, tile)
    openReviewFor('tile:t')
    expect(reviewRepoCwd()).toBe(dir)
    expect($terminalBackend.get()).toBe(main)
    expect(await commit()).toEqual({ asked, backend: tile })
    expect(ran(dir)).toBe(!asked)
  })

  it('a chat just switched to uses the backend its resume named, before any session.info', async () => {
    const dir = repo()

    info('m-rt', repo(), 'local')
    select('n-rt')

    const patch = applyRuntimeInfo({ cwd: dir, terminal_backend: 'docker' } as never, { sessionId: 'n-rt' })

    // The folder has moved, the chat's own state has not arrived yet.
    openReviewFor('main')
    expect(reviewRepoCwd()).toBe(dir)
    expect(await commit()).toEqual({ asked: true, backend: undefined })

    update('n-rt', state => ({ ...state, ...patch }), 'n')
    setWorkspaceCwdOwner('n')
    expect($terminalBackend.get()).toBe('local')
    expect(await commit()).toEqual({ asked: true, backend: 'docker' })
    expect(ran(dir)).toBe(false)
  })

  it.each([
    ['no chat has reported', () => undefined],
    ['its gateway named none', dir => info('m-rt', dir)],
    ['its gateway could not tell', dir => info('m-rt', dir, '')],
    ['the folder on screen is not the chat\'s', () => info('m-rt', repo(), 'local')],
    [
      'the gateway came back since',
      dir => {
        info('m-rt', dir, 'local')
        reconcileBusyStatesOnReconnect()
      }
    ],
    [
      'the chat runs on another machine',
      dir => {
        info('m-rt', dir, 'local')
        $sessionTiles.set([
          { ownerRoute: { connectionId: 'far', mode: 'remote', profile: 'default' }, runtimeId: 'm-rt', storedSessionId: 'm' }
        ] as never)
      }
    ]
  ] as [string, (dir: string) => void][])('asks when the backend is not known: %s', async (why, arrange) => {
    const dir = repo()

    arrange(dir)
    setCurrentCwd(dir)
    openReviewFor('main')
    expect(reviewRepoCwd()).toBe(dir)
    expect(await commit()).toEqual({ asked: true, backend: why.includes('could not tell') ? '' : undefined })
    expect(ran(dir)).toBe(false)
  })

  it.each(['tile:t', 'main'])('asks for a chat of another connection, also once that is removed: %s', async target => {
    const dir = repo()
    const local = { id: 'local', kind: 'local', label: 'This computer' }
    const far = { id: 'far', kind: 'remote', label: 'Far', url: 'https://far.example' }
    const ownerRoute = { connectionId: 'far', profile: 'default', targetProfile: 'default' }
    const id = target === 'main' ? 'm' : 't'

    $connection.set({ mode: 'local' } as never)
    $connectionsRegistry.set({ connections: [local, far] } as never)
    setSessionOwnerHint(id, ownerRoute)
    recordSessionEventScope({ connectionId: 'far', profile: 'default', session_id: `${id}-rt` })
    info('m-rt', target === 'main' ? dir : repo(), 'local')

    if (target !== 'main') {
      $sessionTiles.set([{ ownerRoute, runtimeId: 't-rt', storedSessionId: 't' }] as never)
      info('t-rt', dir, 'local')
    }

    openReviewFor(target)
    expect(reviewRepoCwd()).toBe(dir)
    expect(await commit()).toEqual({ asked: true, backend: undefined })

    // What the app does when a saved connection is removed; the chat stays open.
    disposeSecondariesForConnection('far', { redial: false })
    forgetSessionOwnerHintsForConnection('far')
    $connectionsRegistry.set({ connections: [local] } as never)
    expect(await commit()).toEqual({ asked: true, backend: undefined })
    expect(ran(dir)).toBe(false)
  })

  it('commits a chat routed to this computer with its hooks and no question', async () => {
    const dir = repo()

    $connection.set({ mode: 'local' } as never)
    $sessionTiles.set([
      { ownerRoute: { connectionId: 'local', profile: 'default' }, runtimeId: 't-rt', storedSessionId: 't' }
    ] as never)
    info('t-rt', dir, 'local')
    openReviewFor('tile:t')
    expect(await commit()).toEqual({ asked: false, backend: 'local' })
    expect(ran(dir)).toBe(true)
  })

  it('every write names the chat shown when it was clicked', async () => {
    const writes = ['stage', 'unstage', 'revert', 'commit', 'push', 'createPr']

    const review = Object.fromEntries(
      writes.map(write => [
        write,
        vi.fn(async (...args: unknown[]) => {
          sent.push(args.at(-1) as HermesReviewWriteOptions)
          select('elsewhere-rt') // a switch while git runs changes nothing

          return { ok: true, url: '' }
        })
      ])
    )

    Object.assign(window.hermesDesktop.git!.review, review)
    info('m-rt', '/main', 'local')
    $sessionTiles.set([{ runtimeId: 't-rt', storedSessionId: 't' }] as never)
    info('t-rt', '/tile', 'ssh')

    for (const [target, cwd, expected] of [
      ['main', null, { backend: 'local', sessionId: 'm-rt' }],
      ['main', '/main', { backend: 'local', sessionId: 'm-rt' }],
      ['tile:t', '/tile', { backend: 'ssh', sessionId: 't-rt' }]
    ] as const) {
      sent.length = 0
      revealReview(cwd, target)
      requestRevert('a')

      for (const write of [
        () => stageReviewFile('a'),
        () => unstageReviewFile('a'),
        confirmRevert,
        () => commitChanges('m', { push: true }),
        pushChanges,
        createOrOpenPr
      ]) {
        select('m-rt')
        await write()
      }

      expect(sent).toHaveLength(writes.length)
      expect(sent.every(options => options.backend === expected.backend && options.sessionId === expected.sessionId)).toBe(true)
    }
  })
})

import { act, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ComposerScope } from '@/app/chat/composer/scope'
import { useSessionTileActions } from '@/app/chat/session-tile-actions'
import { upsertUnlistedSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { createClientSessionState } from '@/lib/chat-runtime'
import { type ComposerAttachment, createComposerAttachmentScope } from '@/store/composer'
import { $confirmRequest, runConfirm, settleConfirm } from '@/store/confirm'
import { $connection, $sessions, setUnlistedSessionOwnerRows } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import {
  $sessionStates,
  $sessionTiles,
  dropSessionState,
  resetRouteOwnedTileRuntimeBindings,
  resetTileRuntimeBindings,
  type SessionTileDelegate,
  setSessionTileDelegate,
  unbindTileRuntime
} from '@/store/session-states'

import { collectCurrentProvisionalChats, deleteProvisionalChat } from './provisional-chats'

const requestGateway = vi.fn()

vi.mock('@/i18n', () => ({
  useI18n: () => ({ t: { desktop: { promptFailed: 'prompt failed', stopFailed: 'stop failed' } } })
}))

vi.mock('@/hermes', () => ({
  attachRequestTimeoutMs: (chars: number) => Math.min(300_000, Math.max(30_000, Math.ceil(chars / 30_000) * 1_000 + 15_000)),
  HermesGateway: class {},
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

const RUNTIME_ID = 'runtime-draft-tab'
const STORED_ID = 'stored-draft-tab'
const LABEL = 'Untitled chat'

function installDelegate(): void {
  const updateSession: SessionTileDelegate['updateSession'] = (runtimeId, updater) => {
    const next = updater($sessionStates.get()[runtimeId] ?? createClientSessionState(STORED_ID))
    $sessionStates.set({ ...$sessionStates.get(), [runtimeId]: next })

    return next
  }

  setSessionTileDelegate({
    archiveSession: vi.fn(async () => undefined),
    branchSession: vi.fn(async () => undefined),
    branchSessionAtMessage: vi.fn(async () => true),
    deleteSession: vi.fn(async () => undefined),
    executeSlash: vi.fn(async () => undefined),
    interruptSession: vi.fn(async () => undefined),
    resumeTile: vi.fn(async () => RUNTIME_ID),
    submitToSession: vi.fn(async () => ({ runtimeSessionId: RUNTIME_ID, storedSessionId: null })),
    updateSession
  })
}

function createScope(): ComposerScope {
  return {
    $awaitingInput: atom(false),
    $messages: atom([]),
    attachments: createComposerAttachmentScope(),
    target: `tile:${STORED_ID}`
  }
}

const REMOTE_OWNER: SessionOwnerRoute = { connectionId: 'remote-1', profile: 'default' }

function openDraftTab(workspaceMode: 'bots' | 'sessions') {
  upsertUnlistedSessionOwner({ info: {}, session_id: RUNTIME_ID, stored_session_id: STORED_ID }, STORED_ID, null)
  $sessionTiles.set([{ runtimeId: RUNTIME_ID, storedSessionId: STORED_ID, workspaceMode }])
}

const urlAttachment = (): ComposerAttachment => ({
  id: 'url:https://example.com',
  kind: 'url',
  label: 'a link',
  refText: '@url:https://example.com'
})

const draftRow = () => collectCurrentProvisionalChats(LABEL).find(row => row.id === STORED_ID)

/** An attachment-only first send: accepted, but it lists no real row. */
async function sendAttachmentOnly() {
  const scope = createScope()
  scope.attachments.add(urlAttachment())

  const { result } = renderHook(() =>
    useSessionTileActions({ requestGateway, runtimeId: RUNTIME_ID, scope, storedSessionId: STORED_ID })
  )

  await act(async () => {
    await expect(result.current.submitText('')).resolves.toBe(true)
  })
}

/** Delete must wait for the shared confirmation, then remove the row. */
async function expectConfirmedDelete() {
  const row = draftRow()
  expect(row?.provisional).toBe(true)

  const remove = vi.fn(async () => undefined)
  deleteProvisionalChat(row!, remove)

  expect(remove).not.toHaveBeenCalled()
  const pending = $confirmRequest.get()
  expect(pending).toMatchObject({ destructive: true, title: 'Delete chat?' })

  await act(async () => {
    await runConfirm(pending!)
  })

  expect(remove).toHaveBeenCalledWith(STORED_ID, row)
}

describe('deleting a draft tab row after its first send', () => {
  beforeEach(() => {
    requestGateway.mockReset()
    requestGateway.mockImplementation(async (method: string, params: Record<string, unknown>) =>
      method === 'prompt.submit' ? { admission_id: params.submission_id, status: 'started' } : {}
    )
    $connection.set({ mode: 'local' } as never)
    $sessions.set([])
    setUnlistedSessionOwnerRows([])
    $sessionStates.set({ [RUNTIME_ID]: { ...createClientSessionState(STORED_ID), cwd: '/root' } })
    installDelegate()
  })

  afterEach(() => {
    settleConfirm(false)
    $connection.set(null)
    $sessions.set([])
    setUnlistedSessionOwnerRows([])
    $sessionTiles.set([])
    $sessionStates.set({})
  })

  it('still deletes a never-sent draft tab in one click', () => {
    openDraftTab('sessions')
    const remove = vi.fn()

    deleteProvisionalChat(draftRow()!, remove)

    expect(remove).toHaveBeenCalledWith(STORED_ID, expect.objectContaining({ id: STORED_ID }))
    expect($confirmRequest.get()).toBeNull()
  })

  it.each([
    { kind: 'attachment-only first send', mode: 'sessions' as const, text: '', withAttachment: true },
    { kind: 'Bot Mode text first send', mode: 'bots' as const, text: 'hello', withAttachment: false }
  ])('asks before deleting after an $kind that left the row provisional', async ({ mode, text, withAttachment }) => {
    openDraftTab(mode)
    const scope = createScope()

    if (withAttachment) {
      scope.attachments.add(urlAttachment())
    }

    const { result } = renderHook(() =>
      useSessionTileActions({ requestGateway, runtimeId: RUNTIME_ID, scope, storedSessionId: STORED_ID })
    )

    await act(async () => {
      await expect(result.current.submitText(text)).resolves.toBe(true)
    })

    expect(requestGateway.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(true)
    expect($sessionStates.get()[RUNTIME_ID].messages.length).toBeGreaterThan(0)

    // The first send did not list a real row, so the sidebar still shows it as a draft.
    const row = draftRow()
    expect(row?.provisional).toBe(true)

    const remove = vi.fn(async () => undefined)
    deleteProvisionalChat(row!, remove)

    expect(remove).not.toHaveBeenCalled()
    const pending = $confirmRequest.get()
    expect(pending).toMatchObject({ destructive: true, title: 'Delete chat?' })

    await act(async () => {
      await runConfirm(pending!)
    })

    expect(remove).toHaveBeenCalledWith(STORED_ID, row)
  })
  it.each([
    { kind: 'busy', patch: { busy: true } },
    { kind: 'awaiting a response', patch: { awaitingResponse: true } }
  ])('asks before deleting a draft tab whose turn is $kind before any message lands', async ({ patch }) => {
    openDraftTab('sessions')
    $sessionStates.set({ [RUNTIME_ID]: { ...$sessionStates.get()[RUNTIME_ID], ...patch } })

    expect($sessionStates.get()[RUNTIME_ID].messages).toHaveLength(0)
    await expectConfirmedDelete()
  })

  it.each([
    {
      kind: 'a primary reconnect',
      owner: undefined,
      unbind: () => resetTileRuntimeBindings()
    },
    {
      kind: 'its owner connection reopening',
      owner: REMOTE_OWNER,
      unbind: () => resetRouteOwnedTileRuntimeBindings({ connectionId: 'remote-1', profile: 'default' })
    },
    {
      kind: 'session.reclaimed',
      owner: undefined,
      unbind: () => {
        dropSessionState(RUNTIME_ID)
        unbindTileRuntime(RUNTIME_ID)
      }
    }
  ])("still asks after $kind unbinds a sent draft tab's runtime", async ({ owner, unbind }) => {
    openDraftTab('sessions')
    await sendAttachmentOnly()

    if (owner) {
      // The tab's exact owner route is what a secondary connection's reopen
      // matches; stamped after the send so the send itself rides the stub.
      $sessionTiles.set($sessionTiles.get().map(tile => ({ ...tile, ownerRoute: owner })))
    }

    act(unbind)

    expect($sessionTiles.get()[0].runtimeId).toBeUndefined()
    await expectConfirmedDelete()
  })
})

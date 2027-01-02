import { cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { mergeOlderTranscriptPage } from '@/app/chat/transcript-backfill'
import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { $busy, $messages } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { planRestore } from './rewind'

describe('replacing a stored prompt', () => {
  afterEach(() => {
    cleanup()
    clearAllSessionStates()
    $messages.set([])
    $busy.set(false)
  })

  const cases = ['restore', 'edit', 'regenerate'].flatMap(action =>
    ['ack first', 'receipt first', 'no survivor map'].map(order => ({ action, order }))
  )

  it.each(cases)('keeps one prompt after $action and history overlap ($order)', async ({ action, order }) => {
    const messages: ChatMessage[] = [
      {
        id: 'hist-12',
        role: 'user',
        rowId: 12,
        submissionId: 'old',
        submissionIds: ['old', 'batched'],
        parts: [{ ...textPart('prompt'), sourceRowId: 12 }]
      },
      { id: 'hist-13', role: 'assistant', rowId: 13, parts: [textPart('answer')] }
    ]
    $messages.set(messages)
    $busy.set(false)
    let handle!: HarnessHandle
    let submit: Record<string, unknown> = {}

    function complete(submissionId: string) {
      handle.handleEvent({ type: 'message.start', session_id: RUNTIME_SESSION_ID, payload: {} })
      handle.handleEvent({
        type: 'message.complete',
        session_id: RUNTIME_SESSION_ID,
        payload: {
          text: 'new answer',
          persisted_turn: {
            complete: true,
            submission_id: submissionId,
            user_row_id: 20,
            row_ids: [20, 21],
            final_assistant_row_id: 21
          }
        }
      })
    }

    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        submit = params ?? {}
        if (order === 'receipt first') {
          complete((submit.submission_id as string) ?? 'generated-by-host')
        }

        return (order === 'no survivor map' ? {} : { survivor_row_id_map: { 12: null, 13: null } }) as T
      }

      return {} as T
    }

    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
        seedMessages={messages}
      />
    )
    if (action === 'edit') {
      await handle.editMessage({
        content: [{ text: 'edited', type: 'text' }],
        parentId: null,
        role: 'user',
        sourceId: 'hist-12'
      } as never)
    } else if (action === 'regenerate') {
      await handle.reloadFromMessage('hist-13')
    } else {
      await handle.restoreToMessage('hist-12')
    }

    expect(submit.truncate_before_row_id).toBe(12)
    const submissionId = (submit.submission_id as string) ?? 'generated-by-host'
    const text = action === 'edit' ? 'edited' : 'prompt'
    const stored: ChatMessage = { id: 'hist-20', parts: [textPart(text)], role: 'user', rowId: 20, submissionId }
    const optimistic = handle.state().messages[0]

    if (order !== 'receipt first') {
      complete(submissionId)
    }

    if (action === 'regenerate') {
      const [, previous, current] = handle.state().messages
      expect(previous).toMatchObject({ hidden: true, branchGroupId: expect.any(String) })
      expect(current.branchGroupId).toBe(previous.branchGroupId)
    }

    const merged = mergeOlderTranscriptPage(handle.state().messages, [stored])
    expect(merged.filter(m => m.role === 'user').map(m => m.rowId)).toEqual([20])
    expect(handle.state().messages[0].rowId).toBe(20)
    expect(submit.submission_id).toBeTruthy()
    expect(submissionId).not.toBe('old')
    expect(optimistic.id).toBe(`user-${submissionId}`)
    expect(optimistic.submissionIds).toBeUndefined()
    expect(optimistic.parts[0].sourceRowId).toBeUndefined()
    expect(messages[0]).toMatchObject({ rowId: 12, submissionId: 'old' })

    const next = planRestore(merged, merged[0].id)
    expect(next.truncateRowId).toBe(20)
    expect(next.submissionId).not.toBe(submissionId)
    const other = { ...stored, id: 'hist-22', rowId: 22, submissionId: 'another-send' }
    expect(mergeOlderTranscriptPage(merged, [stored, other]).filter(m => m.role === 'user')).toHaveLength(2)
  })

  it('asks to reopen the editor when a sent edit fails, so the typed text is not lost', async () => {
    const messages: ChatMessage[] = [{ id: 'hist-12', role: 'user', rowId: 12, parts: [textPart('prompt')] }]
    $messages.set(messages)
    $busy.set(false)
    let handle!: HarnessHandle

    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={async () => undefined}
        requestGateway={async method => {
          throw new Error(`${method} refused`)
        }}
        seedMessages={messages}
      />
    )

    const edited = { content: [{ text: 'edited', type: 'text' }], parentId: null, role: 'user', sourceId: 'hist-12' }

    expect(await handle.editMessage(edited as never)).toBe(false)
    expect(handle.state().messages).toEqual(messages)
  })
})

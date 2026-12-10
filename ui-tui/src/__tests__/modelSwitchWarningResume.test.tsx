import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React, { useEffect } from 'react'
import { expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { turnController } from '../app/turnController.js'
import { resetTurnState } from '../app/turnStore.js'
import { getUiState, resetUiState } from '../app/uiStore.js'
import { useSessionLifecycle } from '../app/useSessionLifecycle.js'
import type { Msg } from '../types.js'

const WARNING = 'warning: Provider changed for the queued pick.'

const storedRows = (sessionId: string, withWarning = false) =>
  sessionId === 'warning-resume-a'
    ? [
        { role: 'user', text: 'First prompt', timestamp: 1 },
        { role: 'system', text: 'unrelated status', timestamp: 2 },
        { role: 'assistant', text: 'First reply', timestamp: 4 },
        ...(withWarning ? [{ role: 'system', text: WARNING, timestamp: 3.5 }] : [])
      ]
    : [{ role: 'user', text: 'Other conversation', timestamp: 5 }]

it('keeps a deferred warning across resume without duplicating a stored row or unrelated rows', async () => {
  resetUiState()
  resetTurnState()
  turnController.fullReset()
  const history: Msg[] = []
  let storedWarning = false

  const setHistoryItems = (update: Msg[] | ((previous: Msg[]) => Msg[])) => {
    history.splice(0, history.length, ...(typeof update === 'function' ? update([...history]) : update))
  }

  const request = vi.fn(async (_method: string, params: any) => ({
    messages: storedRows(params?.session_id, storedWarning),
    session_id: params?.session_id,
    stored_session_id: params?.session_id
  }))

  let api: null | ReturnType<typeof useSessionLifecycle> = null

  function Probe() {
    const lifecycle = useSessionLifecycle({
      colsRef: { current: 80 },
      composerActions: { setComposerTokens: vi.fn() } as any,
      gw: { isCanonical: true, request } as any,
      panel: vi.fn(),
      rpc: vi.fn(async () => null),
      scrollRef: { current: null },
      setHistoryItems: setHistoryItems as any,
      setLastUserMsg: vi.fn(),
      setSessionStartedAt: vi.fn(),
      setStickyPrompt: vi.fn(),
      setVoiceProcessing: vi.fn(),
      setVoiceRecording: vi.fn(),
      sys: vi.fn()
    })

    useEffect(() => {
      api = lifecycle
    })

    return null
  }

  const stream = () => Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

  const instance = renderSync(React.createElement(Probe), {
    patchConsole: false,
    stderr: stream() as unknown as NodeJS.WriteStream,
    stdin: stream() as unknown as NodeJS.ReadStream,
    stdout: stream() as unknown as NodeJS.WriteStream
  })

  const resume = async (id: string) => {
    await api!.resumeById(id)
    await vi.waitFor(() => expect(getUiState().sid).toBe(id))
  }

  const warnings = () => history.filter(row => row.text === WARNING)

  try {
    await vi.waitFor(() => expect(api).toBeTruthy())
    await resume('warning-resume-a')

    const onEvent = createGatewayEventHandler({
      composer: { setInput: vi.fn() },
      gateway: { gw: { request }, rpc: request },
      session: { STARTUP_RESUME_ID: '', newSession: vi.fn(), resumeById: api!.resumeById, setCatalog: vi.fn() },
      submission: { submitRef: { current: vi.fn() } },
      system: { sys: vi.fn() },
      transcript: {
        appendMessage: (msg: Msg) => setHistoryItems(rows => [...rows, msg]),
        panel: vi.fn(),
        setHistoryItems
      },
      voice: { setProcessing: vi.fn(), setRecording: vi.fn() }
    } as any)

    const event = {
      payload: { kind: 'model-switch-warning', text: WARNING.slice('warning: '.length), timestamp: 3.5 },
      replay_epoch: 'epoch',
      seq: 7,
      session_id: 'warning-resume-a',
      type: 'status.update'
    } as any

    onEvent(event)
    onEvent(event)
    expect(warnings()).toHaveLength(1)

    await resume('warning-resume-b')
    expect(warnings()).toHaveLength(0)

    await resume('warning-resume-a')
    expect(history.map(row => row.text).filter(Boolean)).toEqual([
      'First prompt',
      'unrelated status',
      WARNING,
      'First reply'
    ])

    storedWarning = true
    await resume('warning-resume-b')
    await resume('warning-resume-a')
    expect(warnings()).toHaveLength(1)
    expect(history.filter(row => row.text === 'unrelated status')).toHaveLength(1)

    // Compression rotates the stored key while the live attachment stays the same.
    const live = 'warning-compression-live'
    const snapshot = (session_id: string, stored_session_id: string, profile_name = 'work') =>
      onEvent({ payload: { profile_name, stored_session_id }, session_id, type: 'session.info' })

    await resume(live)
    snapshot(live, 'warning-before')
    onEvent({ ...event, session_id: live })
    snapshot('other-live', 'warning-resume-b')
    snapshot(live, 'warning-resume-b', 'other')
    expect(getUiState().storedSid).toBe('warning-before')
    snapshot(live, 'warning-after')

    await resume('warning-resume-b')
    expect(warnings()).toHaveLength(0)
    await resume('warning-after')
    expect(warnings()).toEqual([{ createdAt: 3.5, role: 'system', text: WARNING }])
  } finally {
    instance.unmount()
    resetUiState()
  }
})

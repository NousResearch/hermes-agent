import { Box } from '@hermes/ink'
import type { AnyGatewayEvent } from '@hermes/shared/gateway-types'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { renderToScreen } from '../../packages/hermes-ink/src/ink/render-to-screen.js'
import { cellAtIndex } from '../../packages/hermes-ink/src/ink/screen.js'
import { applyAgentSnapshot } from '../app/agentRoster.js'
import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import type { GatewayEventHandlerContext } from '../app/interfaces.js'
import { clearSpawnHistory, getSpawnHistory, pushDiskSnapshot } from '../app/spawnHistoryStore.js'
import { turnController } from '../app/turnController.js'
import { getTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { LiveAgentsPanel } from '../components/agentsPanel.js'
import { MessageLine } from '../components/messageLine.js'
import { StreamingAssistant } from '../components/streamingAssistant.js'
import { appendTranscriptMessage } from '../lib/messages.js'
import { DEFAULT_THEME } from '../theme.js'
import type { Msg } from '../types.js'

const cols = 72
const paint = (view: React.ReactElement) => {
  const { height, screen } = renderToScreen(view, cols)

  return Array.from({ length: height }, (_, y) =>
    Array.from({ length: cols }, (_, x) => cellAtIndex(screen, y * cols + x).char).join('').trimEnd()
  ).join('\n')
}

function session() {
  patchUiState({ sid: 'owner' })
  let history: Msg[] = []
  const rpc = vi.fn(async () => null)
  const onEvent = createGatewayEventHandler({
    composer: {},
    gateway: { gw: { request: rpc }, rpc },
    session: {},
    submission: {},
    system: {},
    transcript: {
      appendMessage: (msg: Msg) => {
        history = appendTranscriptMessage(history, msg)
      },
      setHistoryItems: (update: (prev: Msg[]) => Msg[]) => {
        history = update(history)
      }
    },
    voice: {}
  } as unknown as GatewayEventHandlerContext)

  return {
    emit: (type: AnyGatewayEvent['type'], payload: object) =>
      onEvent({ type, session_id: 'owner', payload } as AnyGatewayEvent),
    transcript: () =>
      paint(
        <Box flexDirection="column">
          {history.map((msg, i) => (
            <MessageLine cols={cols} key={i} msg={msg} t={DEFAULT_THEME} />
          ))}
          <StreamingAssistant
            cols={cols}
            detailsMode="collapsed"
            detailsModeCommandOverride={false}
            progress={{ showProgressArea: true }}
          />
        </Box>
      )
  }
}

afterEach(() => {
  turnController.fullReset()
  applyAgentSnapshot(null)
  clearSpawnHistory()
  resetUiState()
})

it('shows the completion header instead of putting the private automation prompt in a user bubble', () => {
  const { emit, transcript } = session()
  const wake = { admission_id: 'wake', automation: true, user: 'private model context' }
  emit('session.info', { pending_submissions: [{ ...wake, status: 'queued' }] })
  emit('message.start', { display_kind: 'async_delegation_complete', display_text: 'Done on node-1 · remote' })
  emit('session.info', { pending_submissions: [{ ...wake, status: 'started' }] })
  expect(transcript()).not.toContain(wake.user)
  expect(transcript()).toContain('Done on node-1 · remote')
})

it('keeps each task paired with its machine from queue to settled transcript and replay', () => {
  const { emit, transcript } = session()
  const a = { goal: 'Inspect parser', subagent_id: 'a', task_index: 0, task_count: 2 }
  const b = { goal: 'Test renderer', subagent_id: 'b', task_index: 1, task_count: 2 }
  emit('message.start', {})
  emit('subagent.spawn_requested', { ...a, machine: 'node-1', remote: true })
  expect(transcript()).toMatch(/queued.*node-1 \(remote\).*Inspect parser/)
  emit('subagent.start', a)
  emit('subagent.start', { ...b, machine: 'node-2', remote: false })
  emit('subagent.tool', { ...b, tool_name: 'read_file' })
  expect(transcript()).toMatch(/running.*node-2 \(local\).*Test renderer/)
  const dock = paint(<LiveAgentsPanel cols={cols} />)
  expect(dock).toContain('node-1 (remote)')
  expect(dock).toContain('node-2 (local)')
  emit('subagent.complete', { ...a, status: 'completed' })
  expect(transcript()).toMatch(/completed.*node-1 \(remote\).*Inspect parser/)
  emit('subagent.complete', { ...b, status: 'failed', machine: 'node-3', remote: true })
  emit('subagent.start', { ...b, machine: 'node-2', remote: false })
  applyAgentSnapshot('owner', { subagents: [{ ...a, machine: 'node-1', remote: true }] })
  emit('session.info', { running: false })
  emit('message.complete', { text: 'Finished.' })
  expect(transcript()).toMatch(/completed.*node-1 \(remote\).*Inspect parser/)
  expect(transcript()).not.toContain('running')
  expect(transcript()).toMatch(/failed.*node-3 \(remote\).*Test renderer/)
  expect(transcript()).not.toContain('node-2')
  expect(getSpawnHistory()[0]?.subagents[0]).toMatchObject({ machine: 'node-1', remote: true })
  pushDiskSnapshot({ subagents: [{ id: 'b', goal: b.goal, machine: 'node-2', remote: false }] }, 'saved.json')
  expect(getSpawnHistory()[0]?.subagents[0]).toMatchObject({ machine: 'node-2', remote: false })
})

it('hydrates live placement and records a late completion without reviving a finished turn', () => {
  const { emit, transcript } = session()
  const child = { goal: 'Review changes', subagent_id: 'bg', task_index: 0, task_count: 1 }
  const snapshot = { subagents: [{ ...child, machine: 'worker', remote: false }], delegations: [] }
  applyAgentSnapshot('owner', snapshot)
  expect(paint(<LiveAgentsPanel cols={cols} />)).toContain('worker (local)')
  emit('subagent.complete', { ...child, status: 'completed' })
  applyAgentSnapshot('owner', snapshot)
  expect(paint(<LiveAgentsPanel cols={cols} />)).not.toContain('worker')
  expect(transcript()).toMatch(/completed.*worker \(local\).*Review changes/)
  expect(getTurnState().subagents).toHaveLength(0)
  emit('subagent.start', { ...child, subagent_id: 'old', goal: 'Legacy child' })
  emit('subagent.start', { ...child, subagent_id: 'partial', goal: 'Partial', machine: 'unknown-side' })
  expect(transcript()).toMatch(/unknown-side · Partial/)
  expect(transcript()).not.toContain('Legacy child')
  expect(paint(<LiveAgentsPanel cols={cols} />)).not.toMatch(/local|remote/)
})

it('retains the archived machine for a background completion delivered after the parent turn', () => {
  const { emit, transcript } = session()
  const child = { goal: 'Run checks', subagent_id: 'later', task_index: 0, task_count: 1 }
  emit('message.start', {})
  emit('subagent.start', { ...child, machine: 'node-1', remote: true })
  emit('message.complete', { text: 'Dispatched.' })
  emit('subagent.complete', { ...child, status: 'completed' })
  emit('subagent.complete', { ...child, status: 'completed' })
  expect(transcript().match(/completed.*node-1 \(remote\).*Run checks/g)).toHaveLength(1)
  expect(getSpawnHistory()[0]?.subagents[0]).toMatchObject({ status: 'completed', machine: 'node-1' })
})

import { describe, expect, it } from 'vitest'

import { assistantTurnMessageIds, isRunBreakingTool, toolStepSignature } from './tool-step'

describe('toolStepSignature', () => {
  it('treats a stretch of activity calls as one step', () => {
    expect(
      toolStepSignature([
        { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
        { type: 'tool-call', toolName: 'terminal', args: { command: 'ls' } }
      ])
    ).toBe('run:0')
  })

  it('does not advance when another call joins the open run', () => {
    const before = toolStepSignature([{ type: 'tool-call', toolName: 'terminal', args: { command: 'sleep 1' } }])
    const after = toolStepSignature([
      { type: 'tool-call', toolName: 'terminal', args: { command: 'sleep 1' } },
      { type: 'tool-call', toolName: 'terminal', args: { command: 'sleep 2' } }
    ])

    expect(after).toBe(before)
  })

  it('advances when a reasoning block appears', () => {
    expect(
      toolStepSignature([
        { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
        { type: 'reasoning', text: 'Now the second step' }
      ])
    ).toBe('run:0|reasoning:1')
  })

  it('advances on the first visible reply token, but not on the empty continuation', () => {
    const empty = toolStepSignature([
      { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
      { type: 'text', text: '' }
    ])
    const streaming = toolStepSignature([
      { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
      { type: 'text', text: 'Here is the answer' }
    ])

    expect(empty).toBe('run:0')
    expect(streaming).toBe('run:0|reply:1')
    // Further tokens are the same step.
    expect(
      toolStepSignature([
        { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
        { type: 'text', text: 'Here is the answer, continued' }
      ])
    ).toBe(streaming)
  })

  it('starts a new run after a card rather than merging across it', () => {
    expect(
      toolStepSignature([
        { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
        { type: 'tool-call', toolName: 'patch', args: { path: '/a' } },
        { type: 'tool-call', toolName: 'read_file', args: { path: '/b' } }
      ])
    ).toBe('run:0|card:1|run:2')
  })

  it('treats a reply text part as a run boundary even before it has content', () => {
    expect(
      toolStepSignature([
        { type: 'tool-call', toolName: 'read_file', args: { path: '/a' } },
        { type: 'text', text: '' },
        { type: 'tool-call', toolName: 'terminal', args: { command: 'ls' } }
      ])
    ).toBe('run:0|run:2')
  })
})

describe('isRunBreakingTool', () => {
  it('keeps ordinary activity inside the run', () => {
    expect(isRunBreakingTool('read_file', { path: '/a' })).toBe(false)
    expect(isRunBreakingTool('terminal', { command: 'ls' })).toBe(false)
  })

  it('breaks on deliverable cards, approvals, and questions', () => {
    expect(isRunBreakingTool('patch', { path: '/a' })).toBe(true)
    expect(isRunBreakingTool('clarify', {})).toBe(true)
    expect(isRunBreakingTool('delegate_task', {})).toBe(true)
  })

  it('breaks on connector calls', () => {
    expect(isRunBreakingTool('manage_connections', { action: 'install', name: 'notion' })).toBe(true)
  })
})

describe('assistantTurnMessageIds', () => {
  it('collects every assistant message after the last user message', () => {
    expect(
      assistantTurnMessageIds(
        [
          { id: 'u1', role: 'user' },
          { id: 'a1', role: 'assistant' },
          { id: 'a2', role: 'assistant' },
          { id: 'u2', role: 'user' },
          { id: 'a3', role: 'assistant' }
        ],
        'a3'
      )
    ).toEqual(['a3'])
  })

  it('includes earlier assistant messages in the same turn', () => {
    expect(
      assistantTurnMessageIds(
        [
          { id: 'u1', role: 'user' },
          { id: 'a1', role: 'assistant' },
          { id: 'u2', role: 'user' },
          { id: 'a2', role: 'assistant' },
          { id: 'a3', role: 'assistant' }
        ],
        'a3'
      )
    ).toEqual(['a2', 'a3'])
  })

  it('falls back to the message when the thread does not know it', () => {
    expect(assistantTurnMessageIds([{ id: 'u1', role: 'user' }], 'missing')).toEqual(['missing'])
  })
})

import { describe, expect, it } from 'vitest'

import { resolveDesktopCommand } from '@/lib/desktop-slash-commands'
import { applyReasoningSlashResult, reasoningSlashParams } from '@/lib/reasoning-slash'
import {
  $reasoningCollapsedByDefault,
  $showReasoning,
  setReasoningCollapsedByDefault,
  setShowReasoningFromConfig
} from '@/store/reasoning-disclosure'

// `/reasoning hide` typed into the Desktop composer must gate Thinking blocks
// in the transcript immediately (#111761, #49664): the renderer mirrors the
// gateway's `config.set key=reasoning` answer instead of waiting for the next
// config refresh.
describe('/reasoning slash command', () => {
  it('runs as a desktop action instead of the slash worker', () => {
    expect(resolveDesktopCommand('/reasoning')?.surface.kind).toBe('action')
  })

  it('builds the gateway config.set payload, honoring the scope flags', () => {
    expect(reasoningSlashParams('hide', 's1')).toEqual({ key: 'reasoning', session_id: 's1', value: 'hide' })
    expect(reasoningSlashParams('high --global', 's1')).toEqual({
      key: 'reasoning',
      scope: 'global',
      session_id: 's1',
      value: 'high'
    })
    expect(reasoningSlashParams('   ', 's1')).toBeNull()
  })

  it('flips the Thinking gate on hide/show and leaves it alone for effort levels', () => {
    setShowReasoningFromConfig(true)
    applyReasoningSlashResult('hide')
    expect($showReasoning.get()).toBe(false)
    applyReasoningSlashResult('high')
    expect($showReasoning.get()).toBe(false)
    applyReasoningSlashResult('show')
    expect($showReasoning.get()).toBe(true)
  })

  it('toggles reasoning collapse preference on full and clamp without changing show_reasoning', () => {
    setShowReasoningFromConfig(true)
    setReasoningCollapsedByDefault(true)
    applyReasoningSlashResult('full')
    expect($reasoningCollapsedByDefault.get()).toBe(false)
    expect($showReasoning.get()).toBe(true)
    applyReasoningSlashResult('clamp')
    expect($reasoningCollapsedByDefault.get()).toBe(true)
    expect($showReasoning.get()).toBe(true)
  })
})

import { atom } from 'nanostores'
import { afterEach, describe, expect, it } from 'vitest'

import { providePortalPresentation } from '@/store/shell-presentation'

import { buildToolView, type ToolPart } from './fallback-model'

const portal = atom(false)

// Direct, and through the tool_call bridge (gateway label as toolName, the called tool in innerToolName).
const PATHS = {
  direct: { toolName: 'cronjob_manage' },
  bridged: { innerToolName: 'cronjob_manage', toolName: 'Scheduling  create' }
}

const title = (path: keyof typeof PATHS, args: Record<string, unknown>, result?: unknown) =>
  buildToolView({ args, result, toolCallId: 'c', type: 'tool-call', ...PATHS[path] } as ToolPart, '').title

afterEach(() => portal.set(false))

describe.each(['direct', 'bridged'] as const)('the cron row in the redesign speaks of routines (%s)', path => {
  it('uses the routine wording while running, when done, and with no name', () => {
    providePortalPresentation(portal)
    portal.set(true)

    expect(title(path, { action: 'create', name: 'Call the bank' })).toBe('Setting up a routine')
    expect(title(path, { action: 'create' }, { success: true, name: 'Call the bank' })).toBe('Set up "Call the bank"')
    expect(title(path, { action: 'update' }, { success: true, job: { name: 'Water' } })).toBe('Updated "Water"')
    expect(title(path, { action: 'remove' }, { success: true, removed_job: { name: 'Water' } })).toBe('Removed "Water"')
    expect(title(path, { action: 'pause' }, { success: true, job: { name: 'Water' } })).toBe('Paused "Water"')
    expect(title(path, { action: 'resume' }, { success: true, job: { name: 'Water' } })).toBe('Resumed "Water"')
    expect(title(path, { action: 'create' }, { success: true })).toBe('Set up a routine')
    expect(title(path, { action: 'pause' }, { success: true })).toBe('Paused a routine')
    expect(title(path, { action: 'create' }, { success: false, error: 'Invalid schedule' })).toBe(
      'Failed to save routine'
    )
  })

  it('keeps the classic wording outside the redesign', () => {
    providePortalPresentation(portal)
    expect(title(path, { action: 'create' }, { success: true, name: 'Call the bank' })).toBe(
      'Scheduled "Call the bank"'
    )
  })
})

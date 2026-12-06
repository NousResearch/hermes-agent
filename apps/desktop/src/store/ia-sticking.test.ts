// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type * as HermesApi from '@/hermes'
import { getSkills, type SkillInfo } from '@/hermes'

import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from './desktop-metrics'
import {
  immediateMetricsLocks,
  setMetricsGate,
  settleMetrics,
  storedMetricsRecords
} from './desktop-metrics-test-locks'
import { createdSkillCount, noteSkillManageComplete } from './ia-sticking'
import { $shellChoice } from './shell-variant'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getSkills: vi.fn()
}))

async function recorded(prefix: string): Promise<Record<string, number>> {
  await settleMetrics()

  return Object.fromEntries(
    storedMetricsRecords()
      .flatMap(record => Object.entries(record.today?.actions ?? {}))
      .filter(([key]) => key.startsWith(prefix))
  )
}

const skill = (name: string, provenance: SkillInfo['provenance']): SkillInfo => ({
  category: 'private-category',
  description: 'private description',
  enabled: true,
  name,
  provenance
})

const created = { message: "Skill 'private-skill' created.", success: true }

beforeEach(() => {
  immediateMetricsLocks()
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  $apiRequestScope.set({ connectionId: 'gateway', profile: 'default' })
  bindDesktopMetrics(null, 'gateway|default')
  $shellChoice.set(true)
})

afterEach(() => {
  resetDesktopMetricsForTests()
  vi.unstubAllGlobals()
  vi.mocked(getSkills).mockReset()
})

describe('the first skill Hermes saved', () => {
  it('reads what a skill_manage call created: a single create or a batch’s created rows, never a staged one', () => {
    expect(createdSkillCount({ action: 'create', name: 'a' }, created)).toBe(1)
    expect(createdSkillCount({ action: 'patch', name: 'a' }, created)).toBe(0)
    expect(createdSkillCount({ action: 'create', name: 'a' }, { error: 'exists', success: false })).toBe(0)
    expect(createdSkillCount({ action: 'create', name: 'a' }, { staged: true, success: true })).toBe(0)
    expect(
      createdSkillCount(
        { operations: [] },
        {
          results: [
            { action: 'create', name: 'b', success: true },
            { action: 'patch', name: 'c', success: true }
          ],
          success: true
        }
      )
    ).toBe(1)
    // The gateway may hand the result over as its JSON text.
    expect(
      createdSkillCount(
        { operations: [] },
        JSON.stringify({ results: [{ action: 'create', name: 'd', success: true }], success: true })
      )
    ).toBe(1)
    expect(createdSkillCount({ action: 'create', name: 'a' }, 'not json')).toBe(0)
  })

  it('counts once when the agent’s skills are now just the one it created', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    vi.mocked(getSkills).mockResolvedValueOnce([skill('bundled', 'bundled'), skill('private-skill', 'agent')])
    await noteSkillManageComplete({ action: 'create', name: 'private-skill' }, created)

    vi.mocked(getSkills).mockResolvedValueOnce([skill('private-skill', 'agent'), skill('second', 'agent')])
    await noteSkillManageComplete({ action: 'create', name: 'second' }, created)

    expect(await recorded('ia.sticking.')).toEqual({ 'ia.sticking.first_skill|state': 1 })
    expect(JSON.stringify(storedMetricsRecords())).not.toMatch(/private/)
  })

  it('counts a first skill whose declared name differs from the name it was created under', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    vi.mocked(getSkills).mockResolvedValueOnce([skill('bundled', 'bundled'), skill('Weekly Summary', 'agent')])
    await noteSkillManageComplete({ action: 'create', name: 'weekly-summary' }, created)

    expect(await recorded('ia.sticking.')).toEqual({ 'ia.sticking.first_skill|state': 1 })
  })

  it('counts nothing on a backend that names no provenance', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    vi.mocked(getSkills).mockResolvedValueOnce([skill('private-skill', undefined)])
    await noteSkillManageComplete({ action: 'create', name: 'private-skill' }, created)

    expect(await recorded('ia.')).toEqual({})
  })

  it('neither reads the skills nor records while consent is off', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'off')
    await noteSkillManageComplete({ action: 'create', name: 'private-skill' }, created)

    expect(getSkills).not.toHaveBeenCalled()
    expect(await recorded('ia.')).toEqual({})
  })
})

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
import { createdSkillNames, noteSkillManageComplete } from './ia-sticking'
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
    expect(createdSkillNames({ action: 'create', name: 'a' }, created)).toEqual(['a'])
    expect(createdSkillNames({ action: 'patch', name: 'a' }, created)).toEqual([])
    expect(createdSkillNames({ action: 'create', name: 'a' }, { error: 'exists', success: false })).toEqual([])
    expect(createdSkillNames({ action: 'create', name: 'a' }, { staged: true, success: true })).toEqual([])
    expect(
      createdSkillNames(
        { operations: [] },
        {
          results: [
            { action: 'create', name: 'b', success: true },
            { action: 'patch', name: 'c', success: true }
          ],
          success: true
        }
      )
    ).toEqual(['b'])
    // The gateway may hand the result over as its JSON text.
    expect(
      createdSkillNames(
        { operations: [] },
        JSON.stringify({ results: [{ action: 'create', name: 'd', success: true }], success: true })
      )
    ).toEqual(['d'])
    expect(createdSkillNames({ action: 'create', name: 'a' }, 'not json')).toEqual([])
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

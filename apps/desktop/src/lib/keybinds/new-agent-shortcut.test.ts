import { afterEach, describe, expect, it } from 'vitest'

import { $comboIndex, bindingsFor, conflictsFor } from '@/store/keybinds'
import { $newAgentRequest, hostNewAgentRequests, requestNewAgent } from '@/store/new-agent-request'

import { canonicalizeCombo } from './combo'

const unmounts: (() => void)[] = []

afterEach(() => {
  unmounts.splice(0).forEach(unmount => unmount())
})

describe('agents.new', () => {
  it('shares its chord with nothing but session.new and reports no conflict', () => {
    for (const combo of bindingsFor('agents.new')) {
      expect($comboIndex.get().get(canonicalizeCombo(combo))).toEqual(['agents.new', 'session.new'])
      expect(conflictsFor('agents.new', combo)).toEqual([])
      expect(conflictsFor('session.new', combo)).toEqual([])
    }
  })

  it('asks the newest mounted New agent button, and stops once it unmounts', () => {
    const panel = Symbol('panel')
    const header = Symbol('header')
    unmounts.push(hostNewAgentRequests(panel))
    const unmountHeader = hostNewAgentRequests(header)

    expect(requestNewAgent()).toBe(true)
    expect($newAgentRequest.get()?.host).toBe(header)

    unmountHeader()
    const before = $newAgentRequest.get()?.seq ?? 0
    expect(requestNewAgent()).toBe(true)
    expect($newAgentRequest.get()).toEqual({ host: panel, seq: before + 1 })

    unmounts.splice(0).forEach(unmount => unmount())
    expect(requestNewAgent()).toBe(false)
  })
})

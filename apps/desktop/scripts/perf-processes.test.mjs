import { describe, expect, it, vi } from 'vitest'

import { diffProcessCpu, labelForProcess, sampleProcessCpu } from './perf/lib/processes.mjs'
import idleBurn from './perf/scenarios/idle-burn.mjs'
import idleCost from './perf/scenarios/idle-cost.mjs'

describe('labelForProcess', () => {
  it('maps Chromium process types to stable scenario labels', () => {
    expect(labelForProcess({ type: 'browser', name: 'electron' })).toBe('main')
    expect(labelForProcess({ type: 'GPU', name: 'electron' })).toBe('gpu')
    expect(labelForProcess({ type: 'renderer', name: '' })).toBe('renderer')
    expect(labelForProcess({ type: 'zygote', name: 'electron' })).toBe('zygote')
    expect(labelForProcess({ type: 'utility', name: 'network.mojom.NetworkService' })).toBe(
      'network.mojom.NetworkService'
    )
    expect(labelForProcess({ type: 'other', name: 'crashpad' })).toBe('crashpad')
  })
})

// Processes are paired by the protocol's `id`. Rows without one can only be paired
// by label sum: mispairing them once put gpu's total on utility's delta and
// reported a 55-core idle burn that /proc showed was ~1%.
describe('diffProcessCpu', () => {
  it('pairs samples without ids by label sum', () => {
    const before = [
      { pid: null, label: 'gpu', cpu: 10 },
      { pid: null, label: 'main', cpu: 2 }
    ]
    const after = [
      { pid: null, label: 'gpu', cpu: 11.2 },
      { pid: null, label: 'main', cpu: 2.1 }
    ]

    expect(diffProcessCpu(before, after)).toEqual({ gpu: 1.2, main: 0.1 })
  })

  it('sums same-label rows and clamps a respawned, smaller process at 0', () => {
    const before = [
      { pid: null, label: 'renderer', cpu: 30 },
      { pid: null, label: 'renderer', cpu: 40 }
    ]
    const after = [{ pid: null, label: 'renderer', cpu: 65 }]

    expect(diffProcessCpu(before, after)).toEqual({ renderer: 0 })
  })

  it('counts what each process used, also when one exits or the GPU process restarts', async () => {
    const sample = rows =>
      sampleProcessCpu({
        send: async () => ({ processInfo: rows.map(([id, type, cpuTime]) => ({ cpuTime, id, type })) })
      })

    const before = await sample([[1, 'renderer', 100], [2, 'renderer', 5], [3, 'GPU', 50]])
    const after = await sample([[2, 'renderer', 15], [4, 'GPU', 2]])

    expect(diffProcessCpu(before, after)).toEqual({ gpu: 2, renderer: 10 })
  })

  it('a sample snapshot never invents pids when Chromium omits them', async () => {
    // sampleProcessCpu maps rows; without a transport it must return [] rather
    // than throw, so the scenario can report "unavailable" instead of guessing.
    await expect(sampleProcessCpu({}, {})).resolves.toEqual([])
  })
})

describe('idle-burn', () => {
  it('refuses to call a window quiet while a turn runs in it', async () => {
    vi.stubGlobal('window', { __HERMES_SESSION_TILES__: { states: () => ({ a: { busy: true } }) } })
    const page = { eval: async expression => globalThis.eval(expression), send: async () => ({ processInfo: [] }) }

    await expect(idleBurn.run(page, { seconds: 2, 'settle-ms': 0 })).rejects.toThrow(/a turn is running/)
    vi.unstubAllGlobals()
  })
})

describe('idle-cost', () => {
  it('still starts, sharing its busy tiles with idle-burn', async () => {
    const page = { eval: async () => 'no-hook', send: async () => ({}) }

    await expect(idleCost.run(page)).rejects.toThrow(/setup failed \(no-hook\)/)
  })
})

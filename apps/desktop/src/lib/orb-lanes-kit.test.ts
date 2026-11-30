import { describe, expect, it, vi } from 'vitest'

import { LANES_KIT_STATE, lanesKitOrb } from './orb-lanes-kit'
import { ORB_STATES } from './orb-renderers'

describe('lanesKitOrb', () => {
  it('maps every app orb state onto a lanes-kit call state', () => {
    expect(Object.keys(LANES_KIT_STATE).sort()).toEqual([...ORB_STATES].sort())
    expect(LANES_KIT_STATE.tool).toBe('working')
  })

  it('mounts lanes-kit with the named orb, forwards state and level, and destroys', () => {
    const handle = { destroy: vi.fn(), setLevel: vi.fn(), setState: vi.fn() }
    const mountVoiceOrb = vi.fn(() => handle)
    const el = globalThis.document.createElement('span')
    const orb = lanesKitOrb(mountVoiceOrb, { orb: 'ice-orb', theme: 'canvas' })
    const renderer = orb.mount(el, { level: 0.25, size: 24, state: 'tool' })

    expect(mountVoiceOrb).toHaveBeenCalledWith(el.firstElementChild, {
      orb: 'ice-orb',
      size: 24,
      state: 'working',
      theme: 'canvas'
    })
    expect(el.firstElementChild).toBeTruthy()
    expect(handle.setLevel).toHaveBeenCalledWith(0.25)

    renderer.setState('speaking')
    renderer.setLevel?.(0.8)
    renderer.destroy()

    expect(handle.setState).toHaveBeenCalledWith('speaking')
    expect(handle.setLevel).toHaveBeenLastCalledWith(0.8)
    expect(handle.destroy).toHaveBeenCalledTimes(1)
    expect(el.firstElementChild).toBeNull()
  })

  it('tolerates a lanes-kit build without setLevel', () => {
    const handle = { destroy: vi.fn(), setState: vi.fn() }

    const renderer = lanesKitOrb(() => handle).mount(globalThis.document.createElement('span'), {
      level: 0,
      size: 20,
      state: 'idle'
    })

    expect(() => renderer.setLevel?.(0.5)).not.toThrow()
  })
})

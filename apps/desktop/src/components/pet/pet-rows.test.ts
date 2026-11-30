import { describe, expect, it } from 'vitest'

import { mirrorToFace, roamHopRow, roamWalkRow } from './pet-rows'

describe('roamHopRow', () => {
  it("uses the sheet's own jump row for roam hops, never a remapped state", () => {
    expect(roamHopRow('jump', ['idle', 'jumping', 'smiling'])).toBe('jumping')
    expect(roamHopRow('jump')).toBe('jumping')
    expect(roamHopRow('walk', ['idle', 'jumping'])).toBeUndefined()
    expect(roamHopRow('jump', ['idle'])).toBeUndefined()
  })
})

describe('pet facing (pet.json `facing`)', () => {
  it('mirrors only when the art looks away from where the pet should look', () => {
    expect(mirrorToFace(1)).toBe(true) // default art faces left
    expect(mirrorToFace(-1)).toBe(false)
    expect(mirrorToFace(1, 'right')).toBe(false)
    expect(mirrorToFace(-1, 'right')).toBe(true)
  })

  it('the run fallback (no directional rows) honours the art facing; directional rows keep their own', () => {
    const plain = ['idle', 'running']
    expect(roamWalkRow(1, plain)).toEqual({ mirror: true, row: 'running' })
    expect(roamWalkRow(1, plain, 'right')).toEqual({ mirror: false, row: 'running' })
    expect(roamWalkRow(-1, ['idle', 'run'], 'right')).toEqual({ mirror: true, row: 'run' })
    expect(roamWalkRow(1, ['idle', 'running-right', 'running-left'], 'right')).toEqual({
      mirror: false,
      row: 'running-right'
    })
  })

  // Its own row, never the `run` state: a pet.json remap (e.g. to a laptop) must not slide across the window.
  it("walks on the sheet's own run row, or none if the sheet has no run row", () => {
    expect(roamWalkRow(1, ['idle', 'laptop', 'running'])).toEqual({ mirror: true, row: 'running' })
    expect(roamWalkRow(1, ['idle', 'laptop'])).toEqual({ mirror: true })
  })
})

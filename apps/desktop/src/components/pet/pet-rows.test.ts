import { describe, expect, it } from 'vitest'

import { mirrorToFace, roamWalkRow } from './pet-rows'

describe('pet facing (pet.json `facing`)', () => {
  it('mirrors only when the art looks away from where the pet should look', () => {
    expect(mirrorToFace(1)).toBe(true) // default art faces left
    expect(mirrorToFace(-1)).toBe(false)
    expect(mirrorToFace(1, 'right')).toBe(false)
    expect(mirrorToFace(-1, 'right')).toBe(true)
  })

  it('the run fallback (no directional rows) honours the art facing; directional rows keep their own', () => {
    const plain = ['idle', 'running']
    expect(roamWalkRow(1, plain)).toEqual({ mirror: true })
    expect(roamWalkRow(1, plain, 'right')).toEqual({ mirror: false })
    expect(roamWalkRow(-1, plain, 'right')).toEqual({ mirror: true })
    expect(roamWalkRow(1, ['idle', 'running-right', 'running-left'], 'right')).toEqual({ mirror: false, row: 'running-right' })
  })
})

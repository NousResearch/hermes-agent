import { describe, expect, it } from 'vitest'

import { PORTAL_AGENT_HUES, PORTAL_AGENT_MASKS, portalAgentSwatch } from './portal-profile-color'
import { PROFILE_SWATCHES, profileColor } from './profile-color'

describe('portalAgentSwatch', () => {
  it('draws the default agent and unreadable colours in the brand blue mask', () => {
    expect(portalAgentSwatch(null)).toMatchObject({ hue: '#0000f2', id: 'blue', solid: '#0000f2' })
    expect(portalAgentSwatch('var(--accent)')).toMatchObject({ hue: '#0000f2', id: 'blue', solid: '#0000f2' })
    expect(portalAgentSwatch('#808080').id).toBe('blue')
  })

  it('exposes all eight Figma Artwork theme color masks with accessible light-mode solids (HADESK-232/233)', () => {
    expect(PORTAL_AGENT_MASKS.map(m => m.id)).toEqual([
      'blue',
      'violet',
      'pink',
      'red',
      'orange',
      'yellow',
      'green',
      'cyan'
    ])
    expect(portalAgentSwatch('green')).toMatchObject({ hue: '#00f279', id: 'green', solid: '#007a3d' })
    expect(portalAgentSwatch('yellow')).toMatchObject({ hue: '#f2f200', id: 'yellow', solid: '#9e7400' })
    expect(portalAgentSwatch('cyan')).toMatchObject({ hue: '#00f2f2', id: 'cyan', solid: '#00696b' })
  })

  it('snaps every picker swatch and hashed profile hue to one of the eight Figma masks', () => {
    for (const color of [...PROFILE_SWATCHES, profileColor('ops')!, profileColor('research')!]) {
      expect(PORTAL_AGENT_HUES).toContain(portalAgentSwatch(color).hue)
    }
  })

  it('reads hex picks by exact match or hue', () => {
    expect(portalAgentSwatch('#22c55e').id).toBe('green')
    expect(portalAgentSwatch('#e11').id).toBe('red')
    expect(portalAgentSwatch('#7c3aed').id).toBe('violet')
    expect(portalAgentSwatch('#b0124f').id).toBe('pink')
    expect(portalAgentSwatch('#a33f00').id).toBe('orange')
    expect(portalAgentSwatch('#00f2f2').id).toBe('cyan')
  })
})

import { describe, expect, it } from 'vitest'

import { portalAgentSwatch } from './portal-profile-color'

describe('portalAgentSwatch', () => {
  it('draws the default agent and unreadable colours in the brand blue mask', () => {
    expect(portalAgentSwatch(null)).toMatchObject({ hue: '#0000f2', id: 'blue', solid: '#0000f2' })
    expect(portalAgentSwatch('var(--accent)')).toMatchObject({ hue: '#0000f2', id: 'blue', solid: '#0000f2' })
    expect(portalAgentSwatch('#808080').id).toBe('blue')
  })

  it('reads picks by mask id, exact hex or hue', () => {
    expect(portalAgentSwatch('green').id).toBe('green')
    expect(portalAgentSwatch('#22c55e').id).toBe('green')
    expect(portalAgentSwatch('#e11').id).toBe('red')
    expect(portalAgentSwatch('#7c3aed').id).toBe('violet')
    expect(portalAgentSwatch('#b0124f').id).toBe('pink')
    expect(portalAgentSwatch('#a33f00').id).toBe('orange')
    expect(portalAgentSwatch('#00f2f2').id).toBe('cyan')
  })
})

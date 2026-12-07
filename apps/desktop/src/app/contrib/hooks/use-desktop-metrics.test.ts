// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { appearanceStateAreas } from './use-desktop-metrics'

describe('appearanceStateAreas', () => {
  it('reports the color mode, background art and interface mode in a Portal window with its own skin', () => {
    expect(
      appearanceStateAreas({
        artwork: 'ascend',
        customSkin: false,
        interfaceMode: 'simple',
        mode: 'dark',
        portal: true
      })
    ).toEqual(['appearance_mode_dark', 'appearance_art_custom', 'interface_mode_simple'])
  })

  it('leaves background art out when a custom skin paints the Portal shell', () => {
    expect(
      appearanceStateAreas({
        artwork: 'ascend',
        customSkin: true,
        interfaceMode: 'advanced',
        mode: 'light',
        portal: true
      })
    ).toEqual(['appearance_mode_light', 'interface_mode_advanced'])
  })

  it('leaves background art out of Classic but still reports its interface mode', () => {
    expect(
      appearanceStateAreas({
        artwork: 'none',
        customSkin: false,
        interfaceMode: 'simple',
        mode: 'system',
        portal: false
      })
    ).toEqual(['appearance_mode_auto', 'interface_mode_simple'])
  })
})

// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { sidebarMessagingStateAreas } from '@/store/sidebar-messaging'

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

describe('sidebarMessagingStateAreas', () => {
  it('returns no areas when ineligible or sidebar is closed', () => {
    expect(sidebarMessagingStateAreas({ eligible: false, hideMessaging: false, sidebarOpen: true })).toEqual([])
    expect(sidebarMessagingStateAreas({ eligible: false, hideMessaging: true, sidebarOpen: true })).toEqual([])
    expect(sidebarMessagingStateAreas({ eligible: true, hideMessaging: true, sidebarOpen: false })).toEqual([])
  })

  it('returns eligible and optional hidden state areas when eligible and sidebar is open', () => {
    expect(sidebarMessagingStateAreas({ eligible: true, hideMessaging: false, sidebarOpen: true })).toEqual([
      'sidebar_messaging_eligible'
    ])
    expect(sidebarMessagingStateAreas({ eligible: true, hideMessaging: true, sidebarOpen: true })).toEqual([
      'sidebar_messaging_eligible',
      'sidebar_messaging_hidden'
    ])
  })
})

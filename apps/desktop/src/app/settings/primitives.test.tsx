// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { SettingsContent, SettingsSkeleton } from './primitives'

afterEach(cleanup)

describe('SettingsContent and SettingsSkeleton scroll container contract', () => {
  it('stretches SettingsContent to fill remaining vertical flex space so the scrollbar spans the pane', () => {
    const { container } = render(
      <SettingsContent>
        <div>Settings rows</div>
      </SettingsContent>
    )

    const section = container.querySelector('[data-slot="settings-content"]')
    const scroller = section?.firstElementChild

    expect(section?.className).toContain('flex-1')
    expect(section?.className).toContain('flex-col')
    expect(section?.className).toContain('min-h-0')
    expect(scroller?.className).toContain('flex-1')
    expect(scroller?.className).toContain('overflow-y-auto')
  })

  it('does not nest a second settings-content scroller when SettingsSkeleton is rendered inline', () => {
    const { container } = render(
      <SettingsContent>
        <SettingsSkeleton inline sections={[{ heading: true, rows: 2 }]} />
      </SettingsContent>
    )

    expect(container.querySelectorAll('[data-slot="settings-content"]')).toHaveLength(1)
  })
})

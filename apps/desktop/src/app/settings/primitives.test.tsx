// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { SettingsContent, SettingsSkeleton } from './primitives'

afterEach(cleanup)

describe('SettingsSkeleton', () => {
  it('wraps its sections in a single settings-content container by default', () => {
    const { container } = render(<SettingsSkeleton sections={[{ heading: true, rows: 2 }]} />)

    expect(container.querySelectorAll('[data-slot="settings-content"]')).toHaveLength(1)
  })

  it('does not nest a second settings-content container when rendered inline inside SettingsContent', () => {
    const { container } = render(
      <SettingsContent>
        <SettingsSkeleton inline sections={[{ heading: true, rows: 2 }]} />
      </SettingsContent>
    )

    expect(container.querySelectorAll('[data-slot="settings-content"]')).toHaveLength(1)
  })
})

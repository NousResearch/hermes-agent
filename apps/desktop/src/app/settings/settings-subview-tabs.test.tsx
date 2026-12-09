import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { SettingsSubviewTabs } from './settings-subview-tabs'

const TABS = [
  { id: 'accounts', label: 'Accounts' },
  { id: 'keys', label: 'API keys' },
  { id: 'local', label: 'Local models' },
] as const

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

describe('SettingsSubviewTabs', () => {
  it('labels the tablist and roves tabIndex onto only the selected tab', () => {
    render(<SettingsSubviewTabs label="Provider views" onChange={vi.fn()} tabs={TABS} value="keys" />)

    expect(screen.getByRole('tablist', { name: 'Provider views' })).toBeTruthy()
    expect(screen.getAllByRole('tab').map(tab => tab.tabIndex)).toEqual([-1, 0, -1])
  })

  it('moves the selection with ArrowLeft/ArrowRight/Home/End', () => {
    const onChange = vi.fn()
    render(<SettingsSubviewTabs label="Provider views" onChange={onChange} tabs={TABS} value="keys" />)

    const tablist = screen.getByRole('tablist')

    fireEvent.keyDown(tablist, { key: 'ArrowRight' })
    expect(onChange).toHaveBeenLastCalledWith('local')

    fireEvent.keyDown(tablist, { key: 'ArrowLeft' })
    expect(onChange).toHaveBeenLastCalledWith('accounts')

    fireEvent.keyDown(tablist, { key: 'End' })
    expect(onChange).toHaveBeenLastCalledWith('local')

    fireEvent.keyDown(tablist, { key: 'Home' })
    expect(onChange).toHaveBeenLastCalledWith('accounts')
  })

  it('renders nothing in the Classic shell', () => {
    $shellChoice.set(false)
    const { container } = render(
      <SettingsSubviewTabs label="Provider views" onChange={vi.fn()} tabs={TABS} value="accounts" />
    )

    expect(container.querySelector('[role="tablist"]')).toBeNull()
  })
})

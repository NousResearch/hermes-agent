import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { DROPDOWN_KIT } from '@/components/ui/actions-menu'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { $updateStatus } from '@/store/updates'

import { ShellMenuItems } from './shell-menu-items'

function mountShellMenu() {
  return render(
    <MemoryRouter>
      <DropdownMenu open>
        <DropdownMenuContent>
          <ShellMenuItems kit={DROPDOWN_KIT} />
        </DropdownMenuContent>
      </DropdownMenu>
    </MemoryRouter>
  )
}

afterEach(() => {
  $updateStatus.set(null)
  cleanup()
})

describe('ShellMenuItems update row (#165407)', () => {
  it('does not add an Update Hermes row when an update is actually waiting', () => {
    $updateStatus.set({ supported: true, updateAvailable: true, behind: 3 })

    mountShellMenu()

    expect(screen.getByText('Settings')).toBeTruthy()
    expect(screen.queryByText('Update Hermes')).toBeNull()
  })
})

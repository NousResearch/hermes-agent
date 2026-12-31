import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setTerminalTakeover } from '@/app/right-sidebar/store'
import { $terminals } from '@/app/right-sidebar/terminal/terminals'

import { TerminalHostSurface } from './terminal-host'

vi.mock('@/app/right-sidebar/terminal/persistent', () => ({
  PersistentTerminal: () => <div data-testid="mock-persistent-terminal" />
}))

afterEach(() => {
  setTerminalTakeover(false)
  $terminals.set([])
})

describe('TerminalHostSurface lazy latch', () => {
  it('stays unmounted while closed with no persisted terminals, then mounts on takeover open', async () => {
    $terminals.set([])
    setTerminalTakeover(false)

    const { rerender } = render(<TerminalHostSurface onAddSelectionToChat={() => undefined} />)
    expect(screen.queryByTestId('mock-persistent-terminal')).toBeNull()

    setTerminalTakeover(true)
    rerender(<TerminalHostSurface onAddSelectionToChat={() => undefined} />)
    expect(await screen.findByTestId('mock-persistent-terminal')).toBeTruthy()

    // Stays mounted when hidden ("Visibility is not lifecycle").
    setTerminalTakeover(false)
    rerender(<TerminalHostSurface onAddSelectionToChat={() => undefined} />)
    expect(screen.getByTestId('mock-persistent-terminal')).toBeTruthy()
  })
})

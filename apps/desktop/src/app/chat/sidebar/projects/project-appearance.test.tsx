// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '@/components/ui/tooltip'

import { ProjectAppearancePicker } from './project-appearance'

afterEach(cleanup)

describe('ProjectAppearancePicker default icon (HADESK-811)', () => {
  it('offers the default glyph as a choice that clears any stored icon, one the grid lacks included', () => {
    const onIcon = vi.fn()

    render(
      <TooltipProvider>
        <ProjectAppearancePicker
          color={null}
          defaultIcon={{ label: 'Default icon', name: 'folder' }}
          icon="🎯"
          noColorLabel="No color"
          onColor={() => {}}
          onIcon={onIcon}
        />
      </TooltipProvider>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Default icon' }))

    expect(onIcon).toHaveBeenCalledWith(null)
  })
})

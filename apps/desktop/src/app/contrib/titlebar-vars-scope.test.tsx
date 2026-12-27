// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { useContext } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { TitlebarToolsWidthContext } from '../shell/titlebar'

import { ScopedTitlebarBody } from './scoped-titlebar-body'

afterEach(cleanup)

function WidthReader() {
  const width = useContext(TitlebarToolsWidthContext)

  return <div data-testid="reader">{width ?? 'none'}</div>
}

describe('ScopedTitlebarBody', () => {
  it('scopes --shell-preview-toolbar-gap to controls, provides titlebarToolsWidth via context, and omits any wrapper on sessionTab', () => {
    const { container, rerender } = render(
      <ScopedTitlebarBody
        controls={<span data-testid="controls" />}
        sessionTab={<span data-testid="tab" />}
        showChrome
        systemToolsWidth="80px"
        titlebarToolsWidth="120px"
      >
        <WidthReader />
      </ScopedTitlebarBody>
    )

    const controlsWrapper = screen.getByTestId('controls').parentElement!
    expect(controlsWrapper.style.getPropertyValue('--shell-preview-toolbar-gap')).toBe('80px')
    expect(controlsWrapper.style.getPropertyValue('--titlebar-tools-width')).toBe('')
    expect(controlsWrapper.style.getPropertyValue('--titlebar-controls-width')).toBe('')

    const reader = screen.getByTestId('reader')
    expect(reader.textContent).toBe('120px')
    expect(reader.parentElement).toBe(container)
    expect(container.style.getPropertyValue('--titlebar-tools-width')).toBe('')
    expect(container.style.getPropertyValue('--shell-preview-toolbar-gap')).toBe('')

    // No redundant width wrapper around sessionTab (TitlebarSessionTab renders null).
    expect(screen.getByTestId('tab').parentElement).toBe(container)

    rerender(
      <ScopedTitlebarBody
        controls={<span data-testid="controls" />}
        sessionTab={<span data-testid="tab" />}
        showChrome={false}
        systemToolsWidth="96px"
        titlebarToolsWidth="144px"
      >
        <WidthReader />
      </ScopedTitlebarBody>
    )

    expect(screen.queryByTestId('controls')).toBeNull()
    expect(screen.queryByTestId('tab')).toBeNull()
    expect(screen.getByTestId('reader').textContent).toBe('144px')
  })
})

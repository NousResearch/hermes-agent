// @vitest-environment jsdom
import { fireEvent, render } from '@testing-library/react'
import { expect, it } from 'vitest'

import { ConnectorLogo } from './connector-logo'

it('falls back to the connector title when its icon fails and tries a replacement URL', () => {
  const connector = { iconUrl: 'https://example.test/first.svg', name: 'custom-tool', title: 'Reports' }
  const view = render(<ConnectorLogo connector={connector} />)

  try {
    const icon = view.container.querySelector('img')
    if (!icon) {
      throw new Error('Expected the vendor icon')
    }
    expect(icon.getAttribute('src')).toBe(connector.iconUrl)

    fireEvent.error(icon)
    expect(view.container.querySelector('img')).toBeNull()
    expect(view.container.textContent).toBe('R')

    view.rerender(<ConnectorLogo connector={{ ...connector, title: 'Calendar' }} />)
    expect(view.container.textContent).toBe('C')

    const replacement = { ...connector, iconUrl: 'https://example.test/second.svg' }
    view.rerender(<ConnectorLogo connector={replacement} />)
    expect(view.container.querySelector('img')?.getAttribute('src')).toBe(replacement.iconUrl)
  } finally {
    view.unmount()
  }
})

// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { DeveloperRail } from './developer-rail'

afterEach(cleanup)

it('renders nothing because tools are consolidated into the right side panel', () => {
  const { container } = render(<DeveloperRail />)

  expect(container.firstChild).toBeNull()
})

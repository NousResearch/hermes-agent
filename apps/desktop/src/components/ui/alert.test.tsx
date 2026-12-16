import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { Alert, AlertDescription } from './alert'

describe('AlertDescription', () => {
  // A toast or banner carrying a long unbroken URL must wrap it inside the card. The description is
  // a grid: an implicit `auto` column grows to the URL's min-content, and a start-justified child is
  // sized fit-content, which never drops below min-content either. Both need a bound (jsdom has no
  // layout, so the live geometry is in the PR; this pins the two bounds that make it wrap).
  it('bounds its column and its children to the card width so long text wraps', () => {
    const url = `https://example.com/${'a'.repeat(300)}`

    const { container } = render(
      <Alert>
        <AlertDescription>
          <p className="wrap-break-word">{url}</p>
        </AlertDescription>
      </Alert>
    )

    const description = container.querySelector('[data-slot="alert-description"]') as HTMLElement

    expect(description.className).toContain('grid-cols-[minmax(0,1fr)]')
    expect(description.className).toContain('[&>*]:max-w-full')
  })
})

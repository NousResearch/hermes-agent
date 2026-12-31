import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

afterEach(cleanup)

/** Every selector styles.css opts in to text selection. */
const selectors = [
  ...readFileSync(resolve(process.cwd(), 'src/styles.css'), 'utf8')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .matchAll(/([^{}]+)\{[^{}]*[^-]user-select: text;[^{}]*\}/g)
].map(match => match[1].trim())

const selectable = (element: Element) => selectors.some(selector => element.matches(selector))

it('lets a name and an id be selected on a page, and leaves the ones inside a control to the control', () => {
  const { container } = render(
    <main>
      <h1>Morning inbox summary</h1>
      <p>
        ID: <code>3f9c2a</code>
      </p>
      <button type="button">
        <code>3f9c2a</code>
      </button>
      <div role="tab">
        <code>3f9c2a</code>
      </div>
      <div draggable="true">
        <h1>Morning inbox summary</h1>
      </div>
    </main>
  )

  const [name, dragged] = container.querySelectorAll('h1')
  const [id, inButton, inTab] = container.querySelectorAll('code')

  expect([name, id].map(selectable)).toEqual([true, true])
  expect([dragged, inButton, inTab].map(selectable)).toEqual([false, false, false])
})

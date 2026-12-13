// @vitest-environment jsdom
/**
 * The scoped find-in-page walker runs against a React-owned transcript.
 * React's fiber keeps a reference to the text node it rendered and uses that
 * node as the anchor for its next commit — `parent.insertBefore(newNode,
 * anchor)` to place a sibling, `parent.removeChild(anchor)` to drop one.
 *
 * The walker used to REPLACE the matched text node with a fragment, which
 * DETACHES that node. React's anchor was then no longer a child of the
 * parent, so the next commit threw NotFoundError:
 *
 *   "Failed to execute 'insertBefore' on 'Node': The node before which the
 *    new node is to be inserted is not a child of this node."
 *
 * and the sibling variant the same way ("The node to be removed is not a
 * child of this node."). Either one blanks the view until a manual retry.
 *
 * This test drives the REAL walker against a REAL React tree and asserts the
 * ROOT CAUSE is gone: the anchor React holds stays attached, so the commit
 * that used to throw now succeeds. The ErrorBoundary's DOM-desync recovery
 * (see error-boundary.test.tsx) is the containment for the other races; this
 * file is the proof that the walker no longer causes one.
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { Fragment, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { captureFindScope, performScopedFind, releaseFindScope } from './find-in-page-scope'

function plantSurface(): HTMLElement {
  // eslint-disable-next-line no-restricted-globals -- a real DOM surface is what the walker mutates
  const root = document.createElement('div')

  root.setAttribute('data-chat-surface', '')
  // eslint-disable-next-line no-restricted-globals -- the surface must live in the live document
  document.body.appendChild(root)

  return root
}

afterEach(() => {
  releaseFindScope()
  cleanup()
  // eslint-disable-next-line no-restricted-globals -- the planted surface must leave the live document
  document.body.innerHTML = ''
  vi.restoreAllMocks()
})

describe('find walker vs React reconciliation', () => {
  it('keeps the anchor React holds attached, so the next commit does not throw', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    vi.useFakeTimers()

    try {
      const surface = plantSurface()
      let bump = () => {}

      function Chat() {
        const [version, setVersion] = useState(1)

        bump = () => setVersion(2)

        return (
          <div>
            <p>
              {version === 1
                ? [<span key="a">alpha</span>, <Fragment key="t">tail text</Fragment>]
                : [<span key="a">alpha</span>, <em key="x">X</em>, <Fragment key="t">tail text</Fragment>]}
            </p>
          </div>
        )
      }

      render(<Chat />, { container: surface })

      // The text node React rendered for "tail text" — this is the node its
      // fiber holds and will use as the commit anchor.
      const paragraph = surface.querySelector('p')
      const anchor = paragraph?.lastChild as Text | null

      expect(anchor?.nodeType).toBe(Node.TEXT_NODE)

      // The walker highlights "tail" inside that very node.
      captureFindScope()
      performScopedFind(surface, 'tail', { findNext: false, forward: true })

      // THE ROOT-CAUSE ASSERTION: the node React holds must still be a child
      // of its parent. Detaching it is what made the next commit throw.
      expect(anchor?.parentNode).toBe(paragraph)

      // And the commit that used to throw now succeeds.
      await act(async () => {
        bump()
      })

      // The transcript updated in place; nothing was lost.
      expect(screen.queryByText('alpha')).toBeTruthy()
      expect(paragraph?.textContent).toContain('tail text')
    } finally {
      vi.useRealTimers()
    }
  })

  it('leaves no thrown error behind when React commits over a highlighted match', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    try {
      const surface = plantSurface()
      let bump = () => {}

      function Chat() {
        const [version, setVersion] = useState(1)

        bump = () => setVersion(2)

        return (
          <div>
            <p>
              {version === 1
                ? [<span key="a">alpha</span>, <Fragment key="t">tail text</Fragment>]
                : [<span key="a">alpha</span>, <em key="x">X</em>, <Fragment key="t">tail text</Fragment>]}
            </p>
          </div>
        )
      }

      render(<Chat />, { container: surface })

      captureFindScope()
      performScopedFind(surface, 'tail', { findNext: false, forward: true })

      await act(async () => {
        bump()
      })

      // React logs a caught render error through console.error; an uncaught
      // NotFoundError from the commit phase would show up here.
      const desyncErrors = errorSpy.mock.calls.filter(call =>
        call.some(value => String(value).includes('is not a child of this node'))
      )

      expect(desyncErrors.length).toBe(0)
    } finally {
      errorSpy.mockRestore()
    }
  })
})

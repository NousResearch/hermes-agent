// @vitest-environment jsdom
/**
 * The scoped find-in-page walker mutates DOM that React owns: it splits
 * React's text nodes with `parent.replaceChild(fragment, textNode)` and
 * merges them back with `parent.normalize()`. React's fiber keeps a
 * reference to the ORIGINAL text node, so after the walk the reference is
 * detached and React's next commit — which places a new node with
 * `parent.insertBefore(node, getHostSibling(...))` — throws
 *
 *   "Failed to execute 'insertBefore' on 'Node': The node before which the
 *    new node is to be inserted is not a child of this node."
 *
 * and blanks the view until a manual retry.
 *
 * The walker is the ROOT CAUSE; the ErrorBoundary's DOM-desync recovery is
 * the containment (see error-boundary.test.tsx). This test drives the REAL
 * walker against a REAL React tree so the end-to-end guarantee holds: the
 * crash is caught and the view comes back instead of dying.
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { Fragment, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ErrorBoundary } from '@/components/error-boundary'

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
  it('survives the commit-phase desync the walker causes', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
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

      render(
        <ErrorBoundary fallback={() => <div>crashed</div>} label="contrib:workspace">
          <Chat />
        </ErrorBoundary>,
        { container: surface }
      )

      // The walker highlights "tail" INSIDE React's text node — it replaces
      // the text node with a fragment, which detaches the node React's fiber
      // holds.
      captureFindScope()
      performScopedFind(surface, 'tail', { findNext: false, forward: true })

      // React now commits a new sibling that must be placed BEFORE that text.
      await act(async () => {
        bump()
      })

      // The boundary scheduled its recovery; let it run.
      await act(async () => {
        vi.runOnlyPendingTimers()
      })

      const recovered = warnSpy.mock.calls.filter(call =>
        call.some(value => String(value).includes('auto-recovering from DOM desync'))
      )

      expect(recovered.length).toBeGreaterThan(0)
      // The view is back rather than the crash screen.
      expect(screen.queryByText('crashed')).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })
})

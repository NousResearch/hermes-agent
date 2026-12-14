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
 * Wrapping the match in an element has the same effect by another route: the
 * element becomes the text node's new parent, so React's anchor is no longer
 * a child of the element it was rendered into. Cleaning the highlight up
 * then merged React's text nodes away (`parent.normalize()`), which detached
 * the anchor a third way.
 *
 * This test drives the REAL walker against a REAL React tree and asserts the
 * ROOT CAUSE is gone: every anchor React holds stays attached, so the commit
 * that used to throw now succeeds. The ErrorBoundary's DOM-desync recovery
 * (see error-boundary.test.tsx) is the containment for the other races; this
 * file is the proof that the walker no longer causes one.
 */
import { act, cleanup, render } from '@testing-library/react'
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

/** A transcript whose text sits in TWO adjacent text nodes — React's own
 *  shape for two expressions next to each other. The second one is the
 *  anchor the walker used to move. */
function Chat() {
  const [version, setVersion] = useState(1)

  ;(globalThis as unknown as { bump?: () => void }).bump = () => setVersion(2)

  return (
    <div>
      <p>
        {version === 1 ? (
          [
            <Fragment key="a">The user </Fragment>,
            <Fragment key="t">workspace tail</Fragment>,
          ]
        ) : (
          [
            <Fragment key="a">The user </Fragment>,
            <em key="x">X</em>,
            <Fragment key="t">workspace tail</Fragment>,
          ]
        )}
      </p>
    </div>
  )
}

/** Every text node React rendered inside the paragraph — the anchors. */
function reactAnchors(paragraph: Element | null): Text[] {
  return [...(paragraph?.childNodes ?? [])].filter(n => n.nodeType === Node.TEXT_NODE) as Text[]
}

afterEach(() => {
  releaseFindScope()
  cleanup()
  // eslint-disable-next-line no-restricted-globals -- the planted surface must leave the live document
  document.body.innerHTML = ''
  vi.restoreAllMocks()
})

describe('find walker vs React reconciliation', () => {
  it('keeps every anchor React holds attached, so the next commit does not throw', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    const surface = plantSurface()

    render(<Chat />, { container: surface })

    const paragraph = surface.querySelector('p')
    const anchors = reactAnchors(paragraph)

    expect(anchors.length).toBeGreaterThan(0)

    // The walker highlights a word inside the SECOND text node.
    captureFindScope()
    performScopedFind(surface, 'workspace', { findNext: false, forward: true })

    // THE ROOT-CAUSE ASSERTION: every node React holds must still be a child
    // of the paragraph. Moving one into a wrapper (or merging it away) is
    // what made the next commit throw.
    for (const anchor of anchors) {
      expect(anchor.parentNode).toBe(paragraph)
    }

    // And the commit that used to throw now succeeds.
    await act(async () => {
      ;(globalThis as unknown as { bump?: () => void }).bump?.()
    })

    expect(paragraph?.textContent).toContain('workspace tail')
  })

  it('leaves no thrown error behind when React commits over a highlighted match', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    const surface = plantSurface()

    render(<Chat />, { container: surface })

    captureFindScope()
    performScopedFind(surface, 'workspace', { findNext: false, forward: true })

    await act(async () => {
      ;(globalThis as unknown as { bump?: () => void }).bump?.()
    })

    // React logs a caught render error through console.error; an uncaught
    // NotFoundError from the commit phase would show up here.
    const desyncErrors = errorSpy.mock.calls.filter(call =>
      call.some(value => String(value).includes('is not a child of this node'))
    )

    expect(desyncErrors.length).toBe(0)
  })

  it('survives a cleanup that runs while React owns the text', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    const surface = plantSurface()

    render(<Chat />, { container: surface })

    const paragraph = surface.querySelector('p')
    const anchors = reactAnchors(paragraph)

    captureFindScope()
    performScopedFind(surface, 'workspace', { findNext: false, forward: true })

    // Clearing the highlights is the path that used to MERGE React's text
    // nodes away (`parent.normalize()`), which detached the anchor the same
    // way. The anchors must survive it.
    performScopedFind(surface, '', { findNext: false, forward: true })

    for (const anchor of anchors) {
      expect(anchor.parentNode).toBe(paragraph)
    }

    await act(async () => {
      ;(globalThis as unknown as { bump?: () => void }).bump?.()
    })

    expect(paragraph?.textContent).toContain('workspace tail')
  })
})

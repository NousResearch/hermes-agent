// @vitest-environment jsdom
/** The translator guard undoes what Chrome's translator does to the DOM.
 *
 *  Chrome's translator moves a text node into a `<font>` element. The app's
 *  framework holds that node as its commit anchor, so the next commit inserts
 *  against an anchor that is no longer a child of the element it rendered it
 *  into, and throws:
 *
 *    Failed to execute 'insertBefore' on 'Node': The node before which the
 *    new node is to be inserted is not a child of this node.
 */
/* eslint-disable no-restricted-globals -- the guard's whole subject is the live
   document: what the translator does to it, and what the framework does with
   its anchors afterwards. A local variable would not be the thing under test. */
import { act, cleanup, render } from '@testing-library/react'
import { Component } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { installTranslatorGuard, isBrowserTranslated, repairTranslatorReParentedNodes } from '@/lib/translator-guard'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  document.documentElement.className = ''
})

/** What a Chromium translator (Chrome, Edge) does to a text node: it moves
 *  the node into a `<font>` wrapper and puts the translated copy beside it.
 *  The framework's anchor — the original text node — is now a child of the
 *  wrapper, not of the element the framework rendered it into. */
function translateAway(node: Text, translatedText = 'TRANSLATED'): void {
  const parent = node.parentNode

  if (!parent) {
    return
  }

  const wrapper = document.createElement('font')

  wrapper.appendChild(document.createTextNode(translatedText))
  // The wrapper takes the node's place, and the node then moves INTO it:
  // that is the re-parenting that breaks the framework's anchor.
  parent.insertBefore(wrapper, node)
  wrapper.appendChild(node)
}

describe('translator guard', () => {
  it('detects a translated document', () => {
    expect(isBrowserTranslated(document)).toBe(false)

    document.documentElement.className = 'translated-ltr'

    expect(isBrowserTranslated(document)).toBe(true)

    document.documentElement.className = ''
    document.body.appendChild(document.createElement('font'))

    expect(isBrowserTranslated(document)).toBe(true)
  })

  it('moves the text node back where the framework expects it', () => {
    const host = document.createElement('div')

    document.body.appendChild(host)

    const text = document.createTextNode('the view')

    host.appendChild(text)

    // The translator re-parents it.
    translateAway(text)

    expect((text.parentNode as Element | null)?.tagName).toBe('FONT')

    const repaired = repairTranslatorReParentedNodes(document.body)

    expect(repaired).toBe(2)
    // Back where the framework put it — and the wrapper is gone.
    expect(text.parentNode).toBe(host)
    expect(host.querySelector('font')).toBeNull()
  })

  it('keeps the framework able to commit after a translation', async () => {
    // The real symptom: the framework's commit inserts before its anchor.
    const errors: string[] = []

    class Anchor extends Component<{ children: React.ReactNode }, { error: Error | null }> {
      state = { error: null as Error | null }

      static getDerivedStateFromError(error: Error) {
        return { error }
      }

      render() {
        if (this.state.error) {
          return <div data-testid="crashed">crashed</div>
        }

        return this.props.children
      }
    }

    function View({ label }: { label: string }) {
      return <p>{label}</p>
    }

    const { container, rerender } = render(
      <Anchor>
        <View label="first" />
      </Anchor>
    )

    const paragraph = container.querySelector('p')!
    const textNode = paragraph.firstChild as Text

    // The translator wraps it.
    translateAway(textNode)

    // Without the guard the next commit throws.
    try {
      act(() => {
        rerender(
          <Anchor>
            <View label="second" />
          </Anchor>
        )
      })
    } catch (error) {
      errors.push(String(error))
    }

    // With the guard, the node is back where the framework expects it, so the
    // commit finds its anchor.
    const uninstall = installTranslatorGuard(document)

    try {
      repairTranslatorReParentedNodes(document.body)

      act(() => {
        rerender(
          <Anchor>
            <View label="third" />
          </Anchor>
        )
      })
    } catch (error) {
      errors.push(String(error))
    } finally {
      uninstall()
    }

    expect(errors).toEqual([])
  })

  it('repairs a translation that arrives after the app started', async () => {
    const uninstall = installTranslatorGuard(document)

    try {
      const host = document.createElement('div')

      document.body.appendChild(host)

      const text = document.createTextNode('streamed in')

      host.appendChild(text)

      // The transcript streams text in; the translator wraps it right after.
      act(() => {
        translateAway(text)
      })

      // Let the observer's microtask run.
      await act(async () => {
        await Promise.resolve()
      })

      expect(text.parentNode).toBe(host)
      expect(host.querySelector('font')).toBeNull()
    } finally {
      uninstall()
    }
  })

  it('leaves the app’s own elements alone', () => {
    const host = document.createElement('div')

    document.body.appendChild(host)

    // A wrapper holding an element, not a text node: the translator wrapped
    // something the app rendered inside. Moving its element out would break
    // the app's own tree, so the guard leaves it.
    const wrapper = document.createElement('font')
    const element = document.createElement('span')

    element.textContent = 'app content'
    wrapper.appendChild(element)
    host.appendChild(wrapper)

    repairTranslatorReParentedNodes(document.body)

    expect(element.parentNode).toBe(wrapper)
    expect(wrapper.parentNode).toBe(host)
  })
})

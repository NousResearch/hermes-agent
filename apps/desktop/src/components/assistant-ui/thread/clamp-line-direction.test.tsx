import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { $touchPointer } from '@/lib/touch-interaction'
import { $textDirection } from '@/store/text-direction'

import {
  assistantMessage,
  stubThreadEnvironment,
  stubThreadViewportSize,
  ThreadRuntime,
  userMessage
} from '../test-utils'

import { firstLineDirection } from './clamp-line-direction'
import { UserMessageText } from './user-message-text'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const ARABIC = 'مرحبا بك في مساحة العمل التجريبية'
const HEBREW = 'שלום לכולם וברוכים הבאים'

function lineDirectionOf(text: string) {
  const { container } = render(<UserMessageText text={text} />)

  return firstLineDirection(container.querySelector("[data-slot='aui_user-message-text']"))
}

afterEach(() => {
  cleanup()
  $textDirection.set('auto')
  $touchPointer.set(false)
})

describe('a prompt’s first-line direction', () => {
  it('follows the first strong character, as the bubble lays the line out', () => {
    expect(lineDirectionOf('Review the workspace report')).toBe('ltr')
    expect(lineDirectionOf(ARABIC)).toBe('rtl')
    expect(lineDirectionOf(HEBREW)).toBe('rtl')
    expect(lineDirectionOf(`42. ${ARABIC} then English`)).toBe('rtl')
  })

  it('goes by bidi class: strong RTL punctuation and marks vote, RTL-script digits do not', () => {
    // Arabic-Indic digits are bidi class AN, so the first strong character is the R.
    expect(lineDirectionOf('١٢٣ Review the report')).toBe('ltr')
    // HEBREW PUNCTUATION MAQAF is R and ARABIC QUESTION MARK is AL, though neither is a letter.
    expect(lineDirectionOf('\u05BE Review the report')).toBe('rtl')
    expect(lineDirectionOf('\u061F Review the report')).toBe('rtl')
    expect(lineDirectionOf('\u200F123 Review the report')).toBe('rtl')
    expect(lineDirectionOf(`\u200E123 ${ARABIC}`)).toBe('ltr')
  })

  it('skips inline code, which is an isolated neutral', () => {
    expect(lineDirectionOf(`\`./run.sh\` ${ARABIC}`)).toBe('rtl')
  })

  it('reads only the first line, and leaves a line with no strong character to its surroundings', () => {
    expect(lineDirectionOf(`Hello\n${ARABIC}`)).toBe('ltr')
    expect(lineDirectionOf(`123 456\n${ARABIC}`)).toBeUndefined()
  })

  it('treats a leading fence as LTR, since fenced code never mirrors', () => {
    expect(lineDirectionOf(`\`\`\`\n${ARABIC}\n\`\`\`\n${ARABIC}`)).toBe('ltr')
  })

  it('takes the reader’s explicit Text direction over the text', () => {
    $textDirection.set('rtl')
    expect(lineDirectionOf('Review the workspace report')).toBe('rtl')
  })
})

async function renderPromptClamp(text: string) {
  render(
    <ThreadRuntime messages={[userMessage('user-1', text), assistantMessage()]}>
      <Thread />
    </ThreadRuntime>
  )
  await screen.findByText(text)

  return () => screen.getByText(text).closest<HTMLElement>('.sticky-human-clamp')!
}

describe('the clamp’s data-clamp-dir', () => {
  it('carries an RTL prompt’s direction in an LTR UI', async () => {
    const clamp = await renderPromptClamp(ARABIC)

    expect(clamp().dataset.clampDir).toBe('rtl')
  })

  it('carries an LTR prompt’s direction and follows a Text direction change', async () => {
    const clamp = await renderPromptClamp('Plain English')

    expect(clamp().dataset.clampDir).toBe('ltr')

    act(() => {
      $textDirection.set('rtl')
    })

    expect(clamp().dataset.clampDir).toBe('rtl')
  })

  it('restamps the clamp a touch <-> mouse layout switch remounts', async () => {
    $touchPointer.set(true)
    const clamp = await renderPromptClamp(ARABIC)
    const touchClamp = clamp()

    expect(touchClamp.dataset.clampDir).toBe('rtl')

    act(() => {
      $touchPointer.set(false)
    })

    expect(clamp()).not.toBe(touchClamp)
    expect(clamp().dataset.clampDir).toBe('rtl')
  })

  it('drops the attribute once the line has no direction of its own, so it follows the UI', async () => {
    $textDirection.set('ltr')
    const clamp = await renderPromptClamp('123 456')

    expect(clamp().dataset.clampDir).toBe('ltr')

    act(() => {
      $textDirection.set('auto')
    })

    expect(clamp().hasAttribute('data-clamp-dir')).toBe(false)
  })
})

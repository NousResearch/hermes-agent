// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'

import { ChatBar } from '../index'
import type { ChatBarState } from '../types'

/** The redesign's composer stylesheet: the toggle's own rule is the fix's contract. */
const CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), '../../../redesign/portal-composer.css'), 'utf8')

/** The declarations of one rule, found by its exact selector. */
function ruleBody(selector: string) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const start = CSS.search(new RegExp(`(^|\\n)${escaped} \\{`))

  expect(start).toBeGreaterThan(-1)

  const open = CSS.indexOf('{', start)

  return CSS.slice(open + 1, CSS.indexOf('}', open))
}

const ROOT = ":root[data-shell='portal'] [data-portal-composer]"
const TOGGLE = `${ROOT} .portal-composer-voice-toggle`
const PILLS = `${ROOT} .portal-composer-tools :is([data-testid='model-pill'], [data-testid='reasoning-pill'])`

const PX = 16
const rem = (value: string) => Number.parseFloat(value) * PX

// The two glyphs the split control frames: the mic button centres its 14px icon
// (`iconSize.sm` — `size-3.5`, asserted on the rendered DOM below), and the toggle centres
// its 12px `chevron-down` codicon (0.75rem, the size portal-voice-options-menu.tsx passes).
const MIC_GLYPH = 0.875 * PX
const CHEVRON_GLYPH = 0.75 * PX

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: true, active: false }
}

function Harness() {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            sessionId="rt-1"
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

describe('the split mic dropdown chevron (HADESK-448)', () => {
  it('renders the mic and its dropdown toggle as one voice cluster', () => {
    const { container } = render(<Harness />)
    const voice = container.querySelector<HTMLElement>("[data-slot='portal-composer-voice']")

    expect(voice).toBeTruthy()
    expect(voice!.querySelector('.portal-composer-mic')).toBeTruthy()
    expect(voice!.querySelector('.portal-composer-voice-toggle')).toBeTruthy()
  })

  it('centres the mic icon the toggle is pulled against (14px) and a 12px chevron', () => {
    const { container } = render(<Harness />)
    const mic = container.querySelector<HTMLElement>('.portal-composer-mic')
    const toggle = container.querySelector<HTMLElement>('.portal-composer-voice-toggle')

    expect(mic!.querySelector('svg')?.getAttribute('class')).toContain('size-3.5')
    expect(toggle!.querySelector('.codicon-chevron-down')).toBeTruthy()
  })

  // The reported defect: the mic's chevron sat 11px off its icon while the model and
  // effort pills kept 6px (`gap: 6px`). The toggle pulls left by its half of the mic
  // button's glyph inset; that inset's control-size term cancels the same term in the
  // margin, so the gap is the constant below — at 36px desktop and 44px touch alike.
  it('gives the mic chevron the same 6px gap the model and effort pills use', () => {
    const margin =
      /margin-inline-start:\s*calc\(([\d.]+)rem - \(var\(--composer-control-size\) - ([\d.]+)rem\) \/ 2\)/.exec(
        ruleBody(TOGGLE)
      )

    expect(margin).toBeTruthy()
    expect(ruleBody(PILLS)).toMatch(/gap:\s*6px/)
    expect(ruleBody(TOGGLE)).toMatch(/width:\s*1\.25rem/)

    const target = rem(margin![1])
    const glyphRem = rem(margin![2])

    for (const control of [rem('2.25'), rem('2.75')]) {
      const marginValue = target - (control - glyphRem) / 2
      const gap = (control - MIC_GLYPH) / 2 + marginValue + (rem('1.25') - CHEVRON_GLYPH) / 2

      expect(gap).toBeCloseTo(6)
    }
  })
})

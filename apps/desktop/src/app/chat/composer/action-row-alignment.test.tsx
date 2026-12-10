// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'

import type { ChatBarState } from './types'

import { ChatBar } from './index'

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

function actionGroups(redesign: boolean) {
  $shellChoice.set(redesign)
  const { container } = render(<Harness />)
  const group = (slot: string) => container.querySelector<HTMLElement>(`[data-slot="${slot}"]`)!.classList

  return { leading: group('composer-leading-actions'), trailing: group('composer-trailing-actions') }
}

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

// #162961: in the redesign's stacked action row the "+" group was top-aligned
// while Send's group was centred, so "+" sat ~8px above mic and Send.
it('centres the leading "+" group on the same axis as Send in the redesign', () => {
  const { leading, trailing } = actionGroups(true)

  expect(trailing.contains('items-center')).toBe(true)
  expect(leading.contains('items-center')).toBe(true)
  expect(leading.contains('items-start')).toBe(false)
})

it('keeps the classic leading group top-aligned', () => {
  const { leading } = actionGroups(false)

  expect(leading.contains('items-start')).toBe(true)
})

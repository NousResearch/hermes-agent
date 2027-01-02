import { cleanup, fireEvent, render } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { $toolDisclosureStates } from '@/store/tool-view'

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('./fallback')

afterEach(() => {
  cleanup()
  $toolDisclosureStates.set({})
})

it('previews stdout while collapsed and exposes the source and remaining output on expansion', () => {
  const code = 'import json\nfor i in range(5):\n    print(i, json.dumps([]))'
  const stdout = '0 []\n1 []\n2 []\n3 []\n4 []'
  const props = {
    args: { code },
    result: { stdout, stdout_bytes_total: stdout.length },
    toolCallId: 'call-code-1',
    toolName: 'execute_code'
  } as unknown as ComponentProps<typeof ToolFallback>
  const { container, getByRole } = render(<ToolFallback {...props} />)

  expect(container.querySelector('[data-slot="tool-code-output"]')?.textContent).toBe('0 [] · 1 [] · 2 []…')
  expect(container.querySelector('[data-slot="tool-input-section"]')).toBeNull()

  fireEvent.click(getByRole('button', { expanded: false }))

  expect(container.querySelector('[data-slot="tool-input-section"] dd')?.textContent).toBe(code)
  expect(container.querySelector('[data-slot="tool-entry-body"] pre')?.textContent).toBe(stdout)
})

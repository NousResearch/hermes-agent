import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { bulkDelta, type CollectionItem, MemoryCollection, SwitchCollection } from './collection-page'

const saveFields = vi.fn(async (_writes: { key: string; value: unknown }[]) => ({}))

vi.mock('./use-config-field-save', () => ({
  useConfigFieldSave: () => ({
    config: { data: {} },
    get: () => true,
    saveFields
  })
}))

afterEach(() => {
  cleanup()
  saveFields.mockReset()
  saveFields.mockResolvedValue({})
})

const items: CollectionItem[] = [
  { enabled: true, id: 'a', name: 'A' },
  { enabled: false, id: 'b', name: 'B' },
  { enabled: false, id: 'c', name: 'Needs setup', needsSetup: 'Needs a key' }
]

describe('collection page states', () => {
  it('shows a real loading state, never the load-failure copy', () => {
    render(
      <SwitchCollection
        bulkNoun="Items"
        failed={false}
        items={[]}
        loading
        onRetry={() => {}}
        onToggle={async () => {}}
        onToggleAll={async () => {}}
        searchPlaceholder="Search items"
      />
    )

    expect(screen.getByText('On')).toBeTruthy()
    expect(window.document.querySelector('[aria-busy="true"]')).toBeTruthy()
    expect(screen.queryByText('Couldn’t load this list.')).toBeNull()
  })

  it('shows the load failure with a working Retry', () => {
    const retry = vi.fn()
    render(
      <SwitchCollection
        bulkNoun="Items"
        failed
        items={[]}
        loading={false}
        onRetry={retry}
        onToggle={async () => {}}
        onToggleAll={async () => {}}
        searchPlaceholder="Search items"
      />
    )

    expect(screen.getByRole('alert').textContent).toContain('Couldn’t load this list.')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(retry).toHaveBeenCalledOnce()
  })

  it('computes only the eligible delta for a bulk flip', () => {
    expect(bulkDelta(items, false).map(item => item.id)).toEqual(['a'])
    expect(bulkDelta(items, true).map(item => item.id)).toEqual(['b'])
  })

  it('offers Turn all off when every eligible row is on, ignoring setup rows', () => {
    const onToggleAll = vi.fn(async () => {})
    render(
      <SwitchCollection
        bulkNoun="Items"
        failed={false}
        items={[
          { enabled: true, id: 'a', name: 'A' },
          { enabled: false, id: 'c', name: 'Needs setup', needsSetup: 'Needs a key' }
        ]}
        loading={false}
        onRetry={() => {}}
        onToggle={async () => {}}
        onToggleAll={onToggleAll}
        searchPlaceholder="Search items"
      />
    )

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off' }))
    expect(onToggleAll).toHaveBeenCalledWith(false)
  })

  it('retries the failed memory write from the banner', async () => {
    saveFields.mockRejectedValueOnce(new Error('gateway down'))
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <MemoryCollection owner={{ connectionId: 'local', profile: 'default' }} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    fireEvent.click(screen.getByRole('switch', { name: 'Memory: On' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(saveFields).toHaveBeenCalledTimes(2))
    expect(saveFields.mock.calls[1]?.[0]).toEqual([{ key: 'memory.memory_enabled', value: false }])
  })
})

import { type PluginRestOptions, queryClient, STATUSBAR_AREAS } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

// The real plugin host, so the count is mounted the way the app mounts it.
import { createPluginContext } from '@/contrib/plugin'
import { registry } from '@/contrib/registry'

import { $boardSlug } from './api'
import plugin from './plugin'

const disposers: Array<() => void> = []

afterEach(() => {
  cleanup()
  disposers
    .splice(0)
    .reverse()
    .forEach(dispose => dispose())
  $boardSlug.set('')
  queryClient.clear()
})

// The count is on every page of the app. Reading the whole board for two numbers cost megabytes per event.
it('counts running and ready cards without reading the board', async () => {
  const paths: string[] = []

  const rest = async <T,>(path: string, _opts?: PluginRestOptions): Promise<T> => {
    paths.push(path)

    return (
      path.startsWith('/stats') ? { by_status: { done: 1_800, ready: 3, running: 2 } } : { latest_event_id: 1 }
    ) as T
  }

  const ctx = createPluginContext('kanban', dispose => disposers.push(dispose))

  await plugin.register({ ...ctx, rest, socket: () => () => undefined })
  $boardSlug.set('ops')
  await Promise.resolve()
  paths.length = 0

  const Count = registry.getArea(STATUSBAR_AREAS.right).find(item => item.id.endsWith('count'))!.render!

  render(<QueryClientProvider client={queryClient}>{Count()}</QueryClientProvider>)

  expect(await screen.findByText('5')).toBeTruthy()
  expect(paths).toEqual(['/stats?board=ops'])
})

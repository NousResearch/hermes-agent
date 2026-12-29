import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $agentPlugins } from '@/store/agent-plugins'
import { clearNotifications } from '@/store/notifications'
import { $activePluginReviews, $pluginUpdateReviews, markPluginReviewsStale } from '@/store/plugin-update-reviews'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { usePluginUpdateReviews } from './use-plugin-update-reviews'

const env = vi.hoisted(() => ({
  connectionId: null as null | string,
  request: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => env.connectionId,
  requestGatewayForAgent: env.request
}))

const list = (name: string, source = 'git', key = name) => ({
  plugins: [
    { description: '', key, name, source, status: 'enabled', update_review_status: 'needs_review', update_target: 'a', version: '1' }
  ]
})

const names = () => $activePluginReviews.get()?.reviews.map(review => review.name)

const switchTo = (connectionId: null | string, profile: string) =>
  act(async () => {
    env.connectionId = connectionId
    $activeGatewayProfile.set(profile)
    $connection.set({ mode: 'local' } as never)
  })

beforeEach(() => {
  vi.useFakeTimers()
  env.request.mockReset().mockResolvedValue(list('notes'))
  env.connectionId = null
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $pluginUpdateReviews.set({})
  $gatewayState.set('open')
})

afterEach(() => {
  cleanup()
  clearNotifications()
  $gatewayState.set('idle')
  $connection.set(null)
  vi.useRealTimers()
})

it('names the agent it reads and never writes the Plugins page’s own list', async () => {
  const page = $agentPlugins.get()
  renderHook(usePluginUpdateReviews)
  await act(async () => {})

  expect(env.request.mock.calls).toEqual([[null, 'default', 'plugins.manage', { action: 'list', profile: 'default' }]])
  expect(names()).toEqual(['notes'])
  expect($agentPlugins.get()).toBe(page)
})

it('drops an answer that lands after the window moved to another agent', async () => {
  let answer: (value: unknown) => void = () => undefined
  env.request.mockReturnValueOnce(new Promise(resolve => (answer = resolve))).mockResolvedValue({ plugins: [] })
  renderHook(usePluginUpdateReviews)
  await switchTo('homelab', 'work')
  await act(async () => answer(list('notes')))

  expect(env.request.mock.lastCall).toEqual(['homelab', 'work', 'plugins.manage', { action: 'list', profile: 'work' }])
  expect(names()).toBeUndefined()
  expect($pluginUpdateReviews.get()).toEqual({})
})

it('shows nothing while disconnected, and reads again on reconnect', async () => {
  renderHook(usePluginUpdateReviews)
  await act(async () => {})
  act(() => $gatewayState.set('closed'))
  expect(names()).toBeUndefined()

  env.request.mockResolvedValue({ plugins: [] })
  await act(async () => $gatewayState.set('open'))
  expect(names()).toBeUndefined()
  expect(env.request).toHaveBeenCalledTimes(2)
})

it('re-reads once after the plugin list changed, and keeps the answer when a read fails', async () => {
  renderHook(usePluginUpdateReviews)
  await act(async () => {})
  env.request.mockRejectedValueOnce(new Error('offline'))
  $agentPlugins.set([])
  $agentPlugins.set([...$agentPlugins.get()])
  await act(async () => vi.advanceTimersByTime(500))
  expect(env.request).toHaveBeenCalledTimes(2)
  expect(names()).toEqual(['notes'])
})

it('leaves out a plugin the Plugins page does not list', async () => {
  env.request.mockResolvedValue(list('irc', 'user', 'platforms/irc'))
  renderHook(usePluginUpdateReviews)
  await act(async () => {})
  expect(names()).toBeUndefined()
})

it('keeps an answer when the read a notice asked for meanwhile fails, and sends only one more', async () => {
  let answer: (value: unknown) => void = () => undefined
  env.request.mockReturnValueOnce(new Promise(resolve => (answer = resolve))).mockRejectedValue(new Error('offline'))
  renderHook(usePluginUpdateReviews)

  for (let notice = 0; notice < 3; notice += 1) {
    markPluginReviewsStale()
    await act(async () => vi.advanceTimersByTime(500))
  }

  expect(env.request).toHaveBeenCalledTimes(1)
  await act(async () => answer(list('notes')))
  expect(env.request).toHaveBeenCalledTimes(2)
  expect(names()).toEqual(['notes'])
})

it('lands what the one more read found', async () => {
  let answer: (value: unknown) => void = () => undefined
  env.request.mockReturnValueOnce(new Promise(resolve => (answer = resolve))).mockResolvedValue(list('maps'))
  renderHook(usePluginUpdateReviews)
  markPluginReviewsStale()
  await act(async () => vi.advanceTimersByTime(500))
  await act(async () => answer(list('notes')))
  expect(names()).toEqual(['maps'])
})

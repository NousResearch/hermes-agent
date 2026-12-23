import { cleanup, renderHook } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'

import { savedResumeLastSession, useResumeLastSession } from './use-resume-last-session'

const record = vi.hoisted(() => ({ value: {} as { data?: unknown; isPending: boolean } }))

vi.mock('@/app/hooks/use-config-record', () => ({ useHermesConfigRecord: () => record.value }))

const read = (answer: typeof record.value, profile = 'work') => {
  record.value = answer
  const { result } = renderHook(() => useResumeLastSession(profile))
  cleanup()

  return result.current
}

beforeEach(() => {
  window.localStorage.clear()
  $connection.set({ mode: 'local' } as never)
})

it('keeps each agent’s last answer for the next launch, and only an answer', () => {
  expect(read({ isPending: true })).toBeUndefined()
  // A read that fails is the default, and says nothing about the setting.
  expect(read({ isPending: false })).toBe(true)
  expect(savedResumeLastSession('work')).toBeUndefined()

  expect(read({ data: { display: { resume_last_session: false } }, isPending: false })).toBe(false)
  expect(savedResumeLastSession('work')).toBe(false)
  expect(savedResumeLastSession('default')).toBeUndefined()

  expect(read({ data: {}, isPending: false })).toBe(true)
  expect(savedResumeLastSession('work')).toBe(true)
})

it('keeps remote and local resume_last_session values isolated and skips writing without a connection', () => {
  const remote = { baseUrl: 'https://remote.example', mode: 'remote' as const }

  $connection.set(null)
  read({ data: { display: { resume_last_session: false } }, isPending: false }, 'default')
  expect(savedResumeLastSession('default')).toBeUndefined()

  $connection.set({ mode: 'local' } as never)
  read({ data: { display: { resume_last_session: false } }, isPending: false }, 'default')
  expect(savedResumeLastSession('default')).toBe(false)

  $connection.set(remote as never)
  read({ data: { display: { resume_last_session: true } }, isPending: false }, 'default')
  expect(savedResumeLastSession('default')).toBe(false)
  expect(savedResumeLastSession('default', remote)).toBe(true)
})

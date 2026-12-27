// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { evaluateExperiments } from './experiments'

const request = vi.fn()
afterEach(() => {
  vi.unstubAllGlobals()
  request.mockReset()
})

it('asks only at the decision, using the page host and a cookie, not the selected gateway', async () => {
  vi.stubGlobal('fetch', request)
  vi.stubGlobal('__HERMES_AUTH_REQUIRED__', true)
  vi.stubGlobal('__HERMES_UI_SURFACE__', 'webapp')
  vi.stubGlobal('__HERMES_BASE_PATH__', '/team')
  expect(request).not.toHaveBeenCalled()
  request.mockResolvedValueOnce(Response.json({ variants: { offer: 'trial', other: 'b' } }))
  expect(await evaluateExperiments(['offer', 'banner'])).toEqual({ offer: 'trial', banner: 'control' })
  const [url, init] = request.mock.calls[0]!
  expect(String(url)).toBe(`${window.location.origin}/team/api/webapp/experiments/evaluate`)
  expect(init.method).toBe('POST')
  expect(init.credentials).toBe('same-origin')
  expect(JSON.parse(init.body)).toEqual({ experiments: ['offer', 'banner'] })
  request.mockRejectedValueOnce(new Error('offline'))
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'control' })
  request.mockResolvedValueOnce(Response.json({ variants: { offer: 'trial' } }, { status: 401 }))
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'control' })
})

it('does not contact a gateway from a missing bridge or a private Webapp', async () => {
  vi.stubGlobal('fetch', request)
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'control' })
  vi.stubGlobal('__HERMES_UI_SURFACE__', 'webapp')
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'control' })
  expect(request).not.toHaveBeenCalled()
})

it('uses only the local native bridge even with a remote gateway selected', async () => {
  vi.stubGlobal('hermesDesktop', { api: request })
  request.mockResolvedValueOnce({ variants: { offer: 'trial', other: 'extra' } })
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'trial' })
  expect(request).toHaveBeenCalledWith({
    path: '/api/webapp/experiments/evaluate',
    method: 'POST',
    body: { experiments: ['offer'] },
    connectionId: 'local',
    passive: true,
    timeoutMs: 5000
  })
  request.mockRejectedValueOnce(new Error('offline'))
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'control' })
  vi.stubGlobal('__HERMES_UI_SURFACE__', 'webapp')
  expect(await evaluateExperiments(['offer'])).toEqual({ offer: 'control' })
  expect(request).toHaveBeenCalledTimes(2)
})

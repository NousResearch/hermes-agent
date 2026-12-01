import { describe, expect, it, vi } from 'vitest'

import { callCommands } from '../app/slash/commands/call.js'

const call = callCommands[0]!

const buildCtx = (responses: Record<string, unknown[]>, canonical = false) => {
  const sys = vi.fn()
  const queue = { ...responses }

  const rpc = vi.fn(async (method: string, params: Record<string, unknown>) => {
    const next = queue[`${method}:${params.action}`]?.shift()

    return next ?? {}
  })

  const request = vi.fn(async () => ({ output: 'ok' }))

  const ctx = {
    gateway: { gw: { isCanonical: canonical, request }, rpc },
    guarded: (fn: (r: unknown) => void) => (r: unknown) => r && fn(r),
    guardedErr: vi.fn(),
    sid: 'sess-a',
    stale: () => false,
    transcript: { sys },
    voice: { setVoiceEnabled: vi.fn(), setVoiceTts: vi.fn() }
  }

  return { ctx: ctx as any, request, rpc, sys }
}

const settle = () => new Promise(resolve => setTimeout(resolve, 0))

describe('/call', () => {
  it('starts a call: voice on, speech on, tells how to hang up', async () => {
    const { ctx, rpc, sys } = buildCtx({
      'voice.call:on': [{ status: 'active', stop_phrases: ['colgar', 'stop'] }],
      'voice.call:status': [{ active: false, holder: '' }]
    })

    call.run('', ctx, '/call')
    await settle()

    expect(rpc).toHaveBeenCalledWith('voice.call', { action: 'on', session_id: 'sess-a' })
    expect(ctx.voice.setVoiceEnabled).toHaveBeenCalledWith(true)
    expect(ctx.voice.setVoiceTts).toHaveBeenCalledWith(true)
    expect(sys.mock.calls[0]![0]).toContain('colgar')
  })

  it('refuses when another session holds the call and leaves this session alone', async () => {
    const { ctx, request, rpc, sys } = buildCtx(
      { 'voice.call:status': [{ active: false, holder: 'sess-b' }] },
      true
    )

    call.run('on', ctx, '/call on')
    await settle()

    expect(sys.mock.calls[0]![0]).toContain('sess-b')
    expect(request).not.toHaveBeenCalled() // no `/voice on` forwarded to the owner
    expect(rpc).not.toHaveBeenCalledWith('voice.call', { action: 'on', session_id: 'sess-a' })
    expect(ctx.voice.setVoiceEnabled).not.toHaveBeenCalled()
  })

  it('a shared (canonical) session turns its owner voice mode on first and keeps speech off', async () => {
    const { ctx, request } = buildCtx(
      { 'voice.call:on': [{ status: 'active', stop_phrases: ['colgar'] }], 'voice.call:status': [{}] },
      true
    )

    call.run('', ctx, '/call')
    await settle()

    expect(request).toHaveBeenCalledWith('slash.exec', { command: 'voice on', session_id: 'sess-a' })
    expect(ctx.voice.setVoiceTts).toHaveBeenCalledWith(false)
  })

  it('/call off hangs up', async () => {
    const { ctx, rpc, sys } = buildCtx({ 'voice.call:off': [{ status: 'ended' }] })

    call.run('off', ctx, '/call off')
    await settle()

    expect(rpc).toHaveBeenCalledWith('voice.call', { action: 'off', session_id: 'sess-a' })
    expect(sys.mock.calls[0]![0]).toMatch(/ended/i)
  })

  it('rejects an unknown argument with the usage line', () => {
    const { ctx, rpc, sys } = buildCtx({})

    call.run('maybe', ctx, '/call maybe')

    expect(sys.mock.calls[0]![0]).toContain('/call')
    expect(rpc).not.toHaveBeenCalled()
  })
})

import { describe, expect, it } from 'vitest'

import { chatMayChangeSetting, fitsChat, settingHref, settingPlace } from './chat-setting-policy'
import { FREE_INPUT_KEYS, SECTIONS } from './constants'

const allKeys = SECTIONS.flatMap(section => section.keys)

describe('chat setting policy', () => {
  it('links every field that takes typed text and every provider, engine or model', () => {
    const linked = allKeys.filter(
      key => FREE_INPUT_KEYS.has(key) || /provider|engine|backend|model|voice_chat_mode/.test(key)
    )

    expect(linked).toEqual(expect.arrayContaining(['tts.piper.voice', 'tts.provider', 'stt.provider']))
    expect(linked.filter(chatMayChangeSetting)).toEqual([])
  })

  it('links what the agent may do, run, reach or sign in with', () => {
    const guarded = allKeys.filter(key =>
      /^(approvals|security|hooks|browser)\.|allowlist|toolsets|_image$|cwd|env_|roots|paths|url|key|token|secret|code_execution|checkpoints\.enabled|fallback|voice\.client_direct/.test(
        key
      )
    )

    expect(guarded.length).toBeGreaterThan(15)
    expect(guarded.filter(chatMayChangeSetting)).toEqual([])
  })

  it('offers no control for a key Settings does not have, however it is spelled', () => {
    for (const key of [
      '',
      'approvals',
      'approvals.deny',
      'APPROVALS.mode',
      ' approvals.mode',
      'hooks.pre_tool_call',
      'model.api_key',
      'custom_providers',
      'constructor',
      '__proto__'
    ]) {
      expect(chatMayChangeSetting(key), key).toBe(false)
    }
  })

  it('links a switch whose value is quoted text, which would draw "off" as on', () => {
    expect(fitsChat('memory.memory_enabled', { type: 'boolean' }, 'off')).toBe(false)
    expect(fitsChat('memory.memory_enabled', { type: 'boolean' }, false)).toBe(true)
  })

  it('links a key to its own row, on the page of the agent that owns the chat', () => {
    const place = settingPlace('approvals.mode')!
    const mine = new URLSearchParams(settingHref(place, { connectionId: 'local', profile: 'work' }).split('?')[1])

    expect(mine.get('tab')).toBe('config:safety')
    expect(mine.get('field')).toBe('approvals.mode')
    expect([mine.get('connection'), mine.get('agentProfile')]).toEqual(['local', 'work'])
    expect(settingHref(place)).not.toContain('agentProfile')
    expect(settingPlace('model.api_key')).toBeNull()
  })
})

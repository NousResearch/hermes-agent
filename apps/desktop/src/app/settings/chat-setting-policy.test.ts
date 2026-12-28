import { describe, expect, it } from 'vitest'

import { chatMayChangeSetting, settingHref, settingPlace } from './chat-setting-policy'
import { SECTIONS } from './constants'

const allKeys = SECTIONS.flatMap(section => section.keys)

describe('chat setting policy', () => {
  it('never offers a control for what the agent may do, run, reach or sign in with', () => {
    const guarded = allKeys.filter(key =>
      /^(approvals|security|hooks|browser)\.|allowlist|toolsets|backend|_image$|cwd|env_|roots|paths|url|key|token|secret|code_execution|checkpoints\.enabled|\.provider$|fallback|voice\.client_direct/.test(
        key
      )
    )

    expect(guarded.length).toBeGreaterThan(15)
    // The spoken-voice provider is a plain choice on its page; the rest of the match is off limits.
    expect(guarded.filter(chatMayChangeSetting)).toEqual(['tts.provider'])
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

  it('still offers the everyday ones', () => {
    for (const key of ['display.show_reasoning', 'voice.auto_tts', 'memory.memory_char_limit', 'agent.max_turns']) {
      expect(chatMayChangeSetting(key), key).toBe(true)
    }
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

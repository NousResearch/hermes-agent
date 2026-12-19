import { describe, expect, it } from 'vitest'

import {
  desktopClientOrigin,
  isUnsupportedClientOriginError,
  stripUnsupportedClientOrigin,
  withDefaultDesktopOrigin
} from '../canonical-protocol'

describe('desktop client_origin stamping', () => {
  it('stamps text by default and voice for voiceTurn or voice-live surface', () => {
    expect(desktopClientOrigin()).toEqual({ client_id: 'desktop', input_kind: 'text' })
    expect(desktopClientOrigin({ voiceTurn: true })).toEqual({ client_id: 'desktop', input_kind: 'voice' })
    expect(desktopClientOrigin({ surface: 'voice-live' })).toEqual({ client_id: 'desktop', input_kind: 'voice' })
    expect(desktopClientOrigin({ surface: 'hud' })).toEqual({ client_id: 'desktop', input_kind: 'text' })
  })

  it('fills default desktop origin on prompt.submit and prompt.replace_queued without overwriting voice or bot sends', () => {
    const plain = withDefaultDesktopOrigin('prompt.submit', { session_id: 's', text: 'hi' })

    expect(plain.client_origin).toEqual({ client_id: 'desktop', input_kind: 'text' })

    const replaced = withDefaultDesktopOrigin('prompt.replace_queued', {
      session_id: 's',
      admission_id: 'a1',
      submission_id: 'sub1',
      text: 'edited'
    })

    expect(replaced.client_origin).toEqual({ client_id: 'desktop', input_kind: 'text' })

    const voice = withDefaultDesktopOrigin('prompt.submit', {
      session_id: 's',
      text: 'spoken',
      client_origin: { client_id: 'desktop', input_kind: 'voice' }
    })

    expect(voice.client_origin).toEqual({ client_id: 'desktop', input_kind: 'voice' })

    const bot = withDefaultDesktopOrigin('prompt.submit', {
      session_id: 's',
      text: 'bot',
      _turn_author: { is_bot: true }
    })

    expect(bot.client_origin).toBeUndefined()

    const suppressed = withDefaultDesktopOrigin('prompt.submit', {
      session_id: 's',
      text: 'bot kickoff',
      client_origin: null
    })

    expect('client_origin' in suppressed).toBe(false)
  })

  it('detects legacy and canonical backend rejections of client_origin', () => {
    expect(
      isUnsupportedClientOriginError(
        new Error('invalid params for prompt.submit: client_origin: Extra inputs are not permitted')
      )
    ).toBe(true)
    expect(
      isUnsupportedClientOriginError(
        Object.assign(new Error('invalid_params'), {
          code: 4001,
          data: { reason: 'invalid_params', fields: ['client_origin'] }
        })
      )
    ).toBe(true)
    expect(isUnsupportedClientOriginError(new Error('session busy'))).toBe(false)
    expect(
      isUnsupportedClientOriginError(
        Object.assign(new Error('invalid_params'), {
          code: 4001,
          data: { reason: 'invalid_params', fields: ['text'] }
        })
      )
    ).toBe(false)
  })

  it('surfaces validation errors for malformed client_origin values instead of latching unsupported', () => {
    for (const message of [
      'invalid params for prompt.submit: client_origin: client_id failed format validation',
      'invalid params for prompt.submit: client_origin.client_id: String should match pattern',
      'invalid params for prompt.replace_queued: client_origin.input_kind: unsupported input_kind',
      'invalid params for prompt.submit: client_origin: unexpected newline'
    ]) {
      expect(isUnsupportedClientOriginError(new Error(message))).toBe(false)
      expect(isUnsupportedClientOriginError(Object.assign(new Error(message), { code: 4000 }))).toBe(false)
    }
    expect(
      isUnsupportedClientOriginError(
        Object.assign(new Error('invalid_params'), {
          code: 4001,
          data: { reason: 'invalid_params', fields: ['client_origin.client_id'] }
        })
      )
    ).toBe(false)
  })

  it('strips client_origin cleanly for rewind/secondary compat retry without dropping truncation keys', () => {
    const params = {
      session_id: 's',
      text: 'edited ask',
      truncate_before_row_id: 42,
      confirm_truncate: true,
      client_origin: { client_id: 'desktop', input_kind: 'text' }
    }

    const legacyErr = new Error('invalid params for prompt.submit: client_origin: Extra inputs are not permitted')

    expect(stripUnsupportedClientOrigin(params, legacyErr)).toEqual({
      session_id: 's',
      text: 'edited ask',
      truncate_before_row_id: 42,
      confirm_truncate: true
    })
    expect(stripUnsupportedClientOrigin(params, new Error('session busy'))).toBeNull()
    expect(stripUnsupportedClientOrigin({ session_id: 's', text: 'no origin' }, legacyErr)).toBeNull()
  })
})

import { CLIENT_ORIGIN_WIRE_SPEC } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import {
  desktopClientOrigin,
  isUnsupportedClientOriginError,
  stripUnsupportedClientOrigin,
  withDefaultDesktopOrigin
} from '../canonical-protocol'

describe('desktop client_origin stamping', () => {
  it('uses the generated wire validation rules shared with Python', () => {
    expect(CLIENT_ORIGIN_WIRE_SPEC.allowed_keys).toEqual(['client_id', 'input_kind', 'device_label'])
    expect(CLIENT_ORIGIN_WIRE_SPEC.client_id_pattern).toBe('^[a-z0-9][a-z0-9._-]{0,31}$')
    expect(CLIENT_ORIGIN_WIRE_SPEC.device_label_pattern).toBe('^[a-z0-9][a-z0-9 ._-]{0,31}$')
    expect(CLIENT_ORIGIN_WIRE_SPEC.input_kind_aliases).toEqual({
      keyboard: 'text',
      mic: 'voice',
      text: 'text',
      voice: 'voice'
    })
  })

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
    const canonicalRejection = Object.assign(new Error('invalid_params'), {
      code: 4001,
      data: { reason: 'invalid_params', fields: ['client_origin'] }
    })

    // A bare canonical 4001 naming only client_origin means the older server never knew the
    // field only when the payload we sent is well-formed; without params it is ambiguous and
    // must surface rather than latch.
    expect(isUnsupportedClientOriginError(canonicalRejection)).toBe(false)
    expect(
      isUnsupportedClientOriginError(canonicalRejection, {
        client_origin: { client_id: 'desktop', input_kind: 'text' }
      })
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
    expect(
      isUnsupportedClientOriginError(
        Object.assign(new Error('invalid_params'), {
          code: 4001,
          data: { reason: 'invalid_params', fields: ['client_origin'] }
        }),
        { client_origin: { client_id: 'desktop', input_kind: 'text' } }
      )
    ).toBe(true)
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

  it('does not latch a malformed nested client_origin key as an unknown field', () => {
    const nested = new Error(
      'invalid params for prompt.submit: client_origin.foo: Extra inputs are not permitted'
    )
    expect(isUnsupportedClientOriginError(nested)).toBe(false)
    expect(isUnsupportedClientOriginError(nested, {
      client_origin: { client_id: 'desktop', input_kind: 'text', foo: 'bar' }
    })).toBe(false)
    const topLevelMessage = new Error(
      'invalid params for prompt.submit: client_origin: Extra inputs are not permitted'
    )
    expect(isUnsupportedClientOriginError(topLevelMessage, {
      client_origin: { client_id: 'desktop', input_kind: 'text', foo: 'bar' }
    })).toBe(false)
    expect(isUnsupportedClientOriginError(topLevelMessage, {
      client_origin: { client_id: 'desktop', input_kind: 'text' }
    })).toBe(true)
  })

  it('does not latch a top-level canonical client_origin type error on a malformed payload', () => {
    // Old server extra_forbidden and new server wrong-type validation both answer 4001 with
    // fields ['client_origin']; a malformed value must surface as a validation error.
    const canonicalError = Object.assign(new Error('invalid_params'), {
      code: 4001,
      data: { reason: 'invalid_params', fields: ['client_origin'] }
    })
    expect(
      stripUnsupportedClientOrigin(
        { text: 'hi', client_origin: { client_id: 'desktop', input_kind: 'text' } },
        canonicalError
      )
    ).toEqual({ text: 'hi' })
    expect(stripUnsupportedClientOrigin({ text: 'hi', client_origin: 'desktop' }, canonicalError)).toBeNull()
    expect(
      stripUnsupportedClientOrigin({ text: 'hi', client_origin: { client_id: 'bad\ninject' } }, canonicalError)
    ).toBeNull()
    // An explicit field/detail is a handler validation refusal, never an unsupported-field latch.
    const fieldRefusal = Object.assign(new Error('invalid_params'), {
      code: 4001,
      data: {
        reason: 'invalid_params',
        fields: ['client_origin'],
        field: 'client_origin',
        detail: 'client_id failed format validation'
      }
    })
    expect(
      stripUnsupportedClientOrigin(
        { text: 'hi', client_origin: { client_id: 'desktop', input_kind: 'text' } },
        fieldRefusal
      )
    ).toBeNull()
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

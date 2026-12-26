import type { HermesConfigRecord } from '@/types/hermes'

import { getNested, setConfigField } from './helpers'

/** The four independent response-style traits (`display.response_style.<trait>`). Each tunes how
 *  replies read for new chats on one profile; none touches the personality, SOUL or model. */
export const RESPONSE_STYLE_TRAITS = ['warmth', 'enthusiasm', 'formatting', 'emoji'] as const
export type ResponseStyleTrait = (typeof RESPONSE_STYLE_TRAITS)[number]

export const RESPONSE_STYLE_LEVELS = ['less', 'default', 'more'] as const
export type ResponseStyleLevel = (typeof RESPONSE_STYLE_LEVELS)[number]

export const responseStyleKey = (trait: ResponseStyleTrait) => `display.response_style.${trait}`

/** The stored level for *trait*; anything missing or unrecognised reads as `default`. */
export function responseStyleLevel(config: HermesConfigRecord, trait: ResponseStyleTrait): ResponseStyleLevel {
  const raw = getNested(config, responseStyleKey(trait))
  const level = typeof raw === 'string' ? raw.trim().toLowerCase() : ''

  return (RESPONSE_STYLE_LEVELS as readonly string[]).includes(level) ? (level as ResponseStyleLevel) : 'default'
}

/** The config with *trait* set to *level*, through the page draft's field writer. */
export function withResponseStyle(
  config: HermesConfigRecord,
  trait: ResponseStyleTrait,
  level: ResponseStyleLevel
): HermesConfigRecord {
  return setConfigField(config, responseStyleKey(trait), level)
}

export function isResponseStyleCustomized(config: HermesConfigRecord): boolean {
  return RESPONSE_STYLE_TRAITS.some(trait => responseStyleLevel(config, trait) !== 'default')
}

/** Every trait back to `default`. Only traits the config already stores are written, so a reset
 *  of an untouched profile adds no keys. */
export function withResponseStyleReset(config: HermesConfigRecord): HermesConfigRecord {
  return RESPONSE_STYLE_TRAITS.reduce(
    (next, trait) =>
      getNested(next, responseStyleKey(trait)) === undefined ? next : withResponseStyle(next, trait, 'default'),
    config
  )
}

import { modelRetirement } from '@hermes/shared/model-retirement'

import { getLocale, messages } from '../i18n/runtime.js'

/** `Retires Jan 8, 2027` for a published retirement day (`YYYY-MM-DD`); empty without a valid one. */
export function retirementText(day: unknown): string {
  const retirement = modelRetirement(day, getLocale())
  const M = messages().pickers.model

  return retirement ? (retirement.past ? M.retired : M.retires)(retirement.date) : ''
}

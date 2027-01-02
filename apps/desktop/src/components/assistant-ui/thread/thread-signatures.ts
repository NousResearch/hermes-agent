import { messageHeightEntry, messagePaintWeight } from '@/lib/render-weight'

import { responseMessageRole } from './response-group'
import { transcriptIdentitySignature } from './row-keys'

function memoizeByMessages<T extends object>(compute: (messages: readonly T[]) => string) {
  const cache = new WeakMap<readonly T[], string>()

  return (messages: readonly T[]): string => {
    const cached = cache.get(messages)

    if (cached !== undefined) {
      return cached
    }

    const next = compute(messages)
    cache.set(messages, next)

    return next
  }
}

export const memoizedStructuralSignature = memoizeByMessages<Parameters<typeof responseMessageRole>[0] & { id: string }>(
  messages => messages.map((message, index) => `${index}:${message.id}:${responseMessageRole(message)}`).join('\n')
)

export const memoizedWeightSignature = memoizeByMessages<{ content: Parameters<typeof messagePaintWeight>[0] }>(
  messages => messages.map(message => messagePaintWeight(message.content)).join(',')
)

export const memoizedHeightSignature = memoizeByMessages<{ content: Parameters<typeof messageHeightEntry>[0] }>(
  messages => messages.map(message => messageHeightEntry(message.content)).join(',')
)

export const memoizedIdentitySignature = memoizeByMessages<Parameters<typeof transcriptIdentitySignature>[0][number]>(
  messages => transcriptIdentitySignature(messages)
)

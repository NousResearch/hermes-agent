/**
 * The features the Portal has switched on for the signed-in account, as the gateway reads them from
 * its sign-in (`flags` on `GET /api/portal`). A surface that follows a rollout asks here; platform and
 * build switches live in `electron/feature-flags.ts`.
 *
 * The last answer is kept, so a gated surface is there on the first frame of the next launch.
 */
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import { getAccountFeatures } from '@/api/hosted-artifacts'
import { readJson, writeJson } from '@/lib/storage'

import { $activeConnectionId } from './connections'
import { ownerKeyOf } from './library-items'

const STORAGE_KEY = 'hermes.desktop.accountFeatures.v1'

type Kept = Record<string, string[]>

export const $accountFeatures = atom<Kept>(readJson<Kept>(STORAGE_KEY) ?? {})

const inFlight = new Map<string, Promise<void>>()

/** Ask the gateway again. An answer that could not be had keeps the last one. */
export function refreshAccountFeatures(owner = ownerKeyOf($activeConnectionId.get())): Promise<void> {
  const running = inFlight.get(owner)

  if (running) {
    return running
  }

  const run = getAccountFeatures(owner)
    .then(
      features => {
        const next = { ...$accountFeatures.get(), [owner]: features.sort() }

        if (JSON.stringify(next) !== JSON.stringify($accountFeatures.get())) {
          $accountFeatures.set(next)
          writeJson(STORAGE_KEY, next)
        }
      },
      () => undefined
    )
    .finally(() => inFlight.delete(owner))

  inFlight.set(owner, run)

  return run
}

/** Whether the account on the active gateway has `feature`. */
export function useAccountFeature(feature: string): boolean {
  const owner = ownerKeyOf(useStore($activeConnectionId))

  return Boolean(useStore($accountFeatures)[owner]?.includes(feature))
}

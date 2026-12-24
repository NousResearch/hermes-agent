import { invalidateRuntimeReadinessCache } from '@/lib/runtime-readiness'
import { invalidateFreeTierCache } from '@/store/free-tier'

export interface OnboardingScopeRef {
  connectionId?: null | string
  profile?: null | string
}

export const onboardingCacheKey = (scope?: OnboardingScopeRef): string | undefined =>
  scope ? `${(scope.connectionId ?? '').trim()}\0${(scope.profile ?? '').trim() || 'default'}` : undefined

export const clearOnboardingReadCaches = (): void => {
  invalidateRuntimeReadinessCache()
  invalidateFreeTierCache()
}

export const resolveOnboardingRefreshMaxAge = (scope: OnboardingScopeRef | undefined, force?: boolean): number => {
  if (!force) {
    return 30_000
  }

  const key = onboardingCacheKey(scope)

  if (key) {
    invalidateRuntimeReadinessCache(`${key}\0`)
    invalidateFreeTierCache(key)
  }

  return 0
}

export interface CachedResolvedBackend<T extends { args: string[]; bootstrap?: boolean; env: Record<string, string | undefined> }> {
  backend: T
  baseArgs: string[]
  key: string
  resolvedAt: number
}

const RESOLVED_BACKEND_CACHE_TTL_MS = 60_000

export function createResolvedBackendCache<
  T extends { args: string[]; bootstrap?: boolean; env: Record<string, string | undefined> }
>(getKey: () => string) {
  let cached: CachedResolvedBackend<T> | null = null

  return {
    get(backendArgs: string[], bypass: boolean): T | null {
      const key = getKey()

      if (!bypass && cached && cached.key === key && Date.now() - cached.resolvedAt < RESOLVED_BACKEND_CACHE_TTL_MS) {
        return {
          ...cached.backend,
          args: [...cached.baseArgs, ...backendArgs],
          env: { ...cached.backend.env }
        }
      }

      return null
    },
    set(resolved: T, backendArgs: string[], bypass: boolean): void {
      if (!resolved.bootstrap && !bypass) {
        const prefixLen = Math.max(0, resolved.args.length - backendArgs.length)

        cached = {
          backend: { ...resolved, env: { ...resolved.env } },
          baseArgs: resolved.args.slice(0, prefixLen),
          key: getKey(),
          resolvedAt: Date.now()
        }
      }
    }
  }
}

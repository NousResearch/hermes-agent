export function createReactCompilerPool(options: {
  cwd: string
  sourceMap?: boolean
  maxWorkers?: number
  env?: Record<string, string | undefined>
}): {
  workerPath: string
  compile: (code: string, id: string) => Promise<{ code?: string; map?: unknown } | null>
  dispose: () => Promise<void>
}

export function withCompilerCache<P extends { transform: { handler: (...args: any[]) => unknown } }>(
  plugin: P,
  options: {
    command: string
    cacheRoot: string
    base: string
    toolchain: string[]
    env?: Record<string, string | undefined>
    compile?: (code: string, id: string, opts?: any) => Promise<any>
    dispose?: () => Promise<void> | void
  },
): P

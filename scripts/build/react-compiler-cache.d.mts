import type { Plugin } from 'vite'

export declare const COMPILER_CACHE_ROOT_PLUGIN: 'hermes:compiler-cache-root'

export interface WorkerCountOptions {
  env?: Record<string, string | undefined>
  cores?: number
  totalMemoryMb?: number
  cgroupLimitMb?: number | null
  maxWorkers?: number
}

export declare function computeWorkerCount(options?: WorkerCountOptions): number

export interface ResolvedToolchainPackage {
  name: string
  realEntry: string | null
  manifestPath: string | null
}

export declare function resolveToolchainPackages(cwd: string): ResolvedToolchainPackage[]

export interface ReactCompilerPoolOptions {
  cwd: string
  sourceMap?: boolean
  compilerOptions?: Record<string, unknown>
  maxWorkers?: number
  env?: Record<string, string | undefined>
}

export interface ReactCompilerPool {
  workerPath: string
  compile: (code: string, id: string) => Promise<{ code?: string; map?: unknown } | null>
  dispose: () => Promise<void>
}

export declare function createReactCompilerPool(options: ReactCompilerPoolOptions): ReactCompilerPool

export interface ReactCompilerCacheOptions {
  cwd: string
  cacheRoot: string | null
  base: string
  toolchain?: string[]
  compilerOptions?: Record<string, unknown>
  env?: Record<string, string | undefined>
  useWorkerPool?: boolean
  maxWorkers?: number
  poolMinMisses?: number
  generationTtlMs?: number
  compile?: (code: string, id: string, opts?: unknown) => Promise<{ code?: string; map?: unknown } | null>
  dispose?: () => Promise<void> | void
}

export declare function withReactCompilerCache<T extends Plugin | object>(
  plugin: T,
  options: ReactCompilerCacheOptions,
): T

export interface ReactCompilerBuildPluginOptions extends ReactCompilerCacheOptions {
  codeFilter: RegExp | string | Array<RegExp | string>
}

export declare function createReactCompilerBuildPlugin(
  options: ReactCompilerBuildPluginOptions,
): Plugin

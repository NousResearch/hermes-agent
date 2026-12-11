export function computeWorkerCount(options?: {
  env?: Record<string, string | undefined>;
  cores?: number;
  totalMemoryMb?: number;
  cgroupLimitMb?: number | null;
}): number;

export function resolveToolchainPackages(cwd: string): Array<{
  name: string;
  realEntry: string | null;
  manifestPath: string | null;
}>;

export function withReactCompilerCache<P>(
  plugin: P,
  options: {
    cwd: string;
    cacheRoot: string;
    base: string;
    toolchain?: string[];
    compilerOptions?: Record<string, unknown>;
    env?: Record<string, string | undefined>;
    useWorkerPool?: boolean;
  },
): P;

export function workerSlotLimit(options?: {
  env?: NodeJS.ProcessEnv
  platform?: NodeJS.Platform
  argv?: string[]
  interactive?: boolean
  python?: string
  args?: string[]
}): Promise<number | undefined>

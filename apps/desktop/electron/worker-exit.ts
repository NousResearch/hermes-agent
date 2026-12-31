// Windows CreateProcess can outlast a ticket request on a cold or busy
// machine. A worker retiring during that call must get to reap its child.
export const WORKER_LAUNCH_TIMEOUT_MS = 60_000
export const WORKER_EXIT_MS = WORKER_LAUNCH_TIMEOUT_MS + 5000

export async function waitForWorkerExit(done: Promise<unknown>, message: string): Promise<void> {
  const deadline = Promise.withResolvers<never>()
  const timer = setTimeout(() => deadline.reject(new Error(message)), WORKER_EXIT_MS)

  try {
    await Promise.race([done, deadline.promise])
  } finally {
    clearTimeout(timer)
  }
}

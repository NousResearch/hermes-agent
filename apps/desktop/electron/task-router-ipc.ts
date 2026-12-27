/**
 * OPEN-VERSE v2.0.6 / v2.1.0 — Task Router IPC.
 *
 * Same seam as account-sync: main owns the decision, the queue and the wire;
 * the renderer asks for a route, offers the two actions, and paints what main
 * tells it. Nothing here lets the renderer decide a route itself, so a stale
 * window can never disagree with the process that will actually run the task.
 *
 * `submit` is the one call a Task makes: route, then dispatch only on tier 2.
 * Tier 1 returns without touching the network, tier 3 returns the structured
 * status and does nothing else — the Queue/Cancel choice comes back as a
 * separate, explicit call so an accidental double-submit cannot queue twice.
 */

import type { BrowserWindow, IpcMain } from 'electron'

import type { RouteTaskInput, TaskProgress, TaskRouteDecision, TaskRouteEvent, TaskRouter } from './task-router'

export const TASK_ROUTER_EVENT_CHANNEL = 'hermes:task-router:event'

export interface SubmitTaskResult {
  decision: TaskRouteDecision
  /** Tier 2 only; null on tier 1 and tier 3. */
  accepted: boolean | null
  dispatchReason: string | null
}

export interface TaskRouterIpcDeps {
  router: TaskRouter
  windows: () => BrowserWindow[]
}

export function registerTaskRouterIpc(
  ipcMain: Pick<IpcMain, 'handle'>,
  deps: TaskRouterIpcDeps
): { broadcast: (event: TaskRouteEvent) => void; unsubscribe: () => void } {
  const broadcast = (event: TaskRouteEvent): void => {
    for (const win of deps.windows()) {
      const { webContents } = win
      if (webContents && !webContents.isDestroyed()) {
        webContents.send(TASK_ROUTER_EVENT_CHANNEL, event)
      }
    }
  }

  // Router progress -> every window, including the one that did not submit.
  const unsubscribe = deps.router.subscribe(broadcast)

  /** Decide only. Safe for a pre-flight hint: no dispatch, no queue entry. */
  ipcMain.handle('hermes:task-router:route', async (_event, input: RouteTaskInput): Promise<TaskRouteDecision> =>
    deps.router.route(input)
  )

  /** Route, then dispatch on tier 2. Tier 1 and tier 3 are side-effect free. */
  ipcMain.handle(
    'hermes:task-router:submit',
    async (_event, input: RouteTaskInput): Promise<SubmitTaskResult> => {
      const decision = await deps.router.route(input)
      if (decision.tier === 'local') return { decision, accepted: null, dispatchReason: null }
      if (decision.tier === 'unavailable') return { decision, accepted: false, dispatchReason: decision.message }
      const receipt = await deps.router.dispatch(input, decision)
      return { decision, accepted: receipt.accepted, dispatchReason: receipt.reason ?? null }
    }
  )

  ipcMain.handle('hermes:task-router:queue', async (_event, input: RouteTaskInput): Promise<TaskProgress> => {
    const decision = await deps.router.route(input)
    return deps.router.queueTask(input, decision)
  })

  ipcMain.handle('hermes:task-router:cancel', async (_event, taskId: string): Promise<TaskProgress> =>
    deps.router.cancel(taskId)
  )

  ipcMain.handle('hermes:task-router:flush', async (): Promise<number> => deps.router.flushQueue())

  ipcMain.handle('hermes:task-router:queued-count', async (): Promise<number> => deps.router.queuedCount())

  return { broadcast, unsubscribe }
}

/**
 * `preview.servers.*` calls for the Dev servers popover. Every call names the
 * composer's folder; the backend resolves its checkout, so two lanes of one
 * repository are two server sets on two ports.
 */

import type { PreviewRecipe, PreviewServer, RpcMethods } from '@hermes/shared'

import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'

type RpcResult<M extends keyof RpcMethods> = RpcMethods[M]['result']

export type PreviewServersSnapshot = RpcResult<'preview.servers.list'>
export type PreviewServerRow = PreviewServer
export type PreviewRecipeRow = PreviewRecipe
type StartResult = RpcResult<'preview.servers.start'>

function call<T>(method: string, params: Record<string, unknown>): Promise<T> {
  return requestGatewayForAgent<T>(
    $activeConnectionId.get(),
    $activeGatewayProfile.get() || 'default',
    method,
    params,
    undefined,
    undefined,
    { spawnPriority: 'foreground' }
  )
}

export const listPreviewServers = (cwd: string) => call<PreviewServersSnapshot>('preview.servers.list', { cwd })

/** Starts the recipe; `approve` is set only from the user's explicit approval click. */
export const startPreviewServer = (cwd: string, recipeId: string, approve = false) =>
  call<StartResult>('preview.servers.start', { approve, cwd, recipe_id: recipeId })

/** Relaunches the server; `approve` is set only from the user's explicit approval click. */
export const restartPreviewServer = (cwd: string, serverId: string, approve = false) =>
  call<RpcResult<'preview.servers.restart'>>('preview.servers.restart', { approve, cwd, server_id: serverId })

/** One server, or (no id) every server started for this checkout. */
export const stopPreviewServers = (cwd: string, serverId?: string) =>
  call<RpcResult<'preview.servers.stop'>>('preview.servers.stop', { cwd, server_id: serverId })

/** Launch commands not already running, so the list never offers a second copy. */
export function idleRecipes(snapshot: PreviewServersSnapshot): PreviewRecipeRow[] {
  const running = new Set(snapshot.servers.map(server => server.recipe_id))

  return snapshot.recipes.filter(recipe => !running.has(recipe.id))
}

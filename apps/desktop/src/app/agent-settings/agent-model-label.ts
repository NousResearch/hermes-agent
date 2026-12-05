import { formatModelPillLabel } from '@/lib/model-status-label'

/** The short name an agent card shows for its default model: the one the composer pill uses (vendor
 *  prefix and date pins dropped). `null` when the agent has no model set: a provider alone names no
 *  model. */
export function agentModelLabel(model: null | string | undefined): null | string {
  const id = (model ?? '').trim()

  return id ? formatModelPillLabel(id) : null
}

import { machineStatusKind } from '@/app/settings/cloud-machines-state'
import type { DesktopCloudAgent } from '@/global'

export function agentState(agent: DesktopCloudAgent) {
  if (agent.dashboardGatewayState.toLowerCase() === 'down') {
    return 'offline'
  }
  if (agent.status.toLowerCase() === 'sleeping') {
    return 'sleeping'
  }
  const kind = machineStatusKind({ status: agent.status, isSleeping: Boolean(agent.isSleeping) })
  if (kind === 'error' || kind === 'stopped') {
    return kind
  }

  return agent.dashboardUrl ? kind : 'starting'
}

/** Whether connecting can work now. It wakes an agent that scaled to zero, not a stopped one. */
export function canOpen(agent: DesktopCloudAgent): boolean {
  const state = agentState(agent)

  return state === 'running' || state === 'unknown' || (state === 'sleeping' && Boolean(agent.isSleeping))
}

/** The agents setup may open by itself, those already awake ahead of any that must wake. */
export function openOrder(agents: DesktopCloudAgent[]): DesktopCloudAgent[] {
  return agents.filter(agent => canOpen(agent) && !agent.keptOut).sort((a, b) => Number(Boolean(a.isSleeping)) - Number(Boolean(b.isSleeping)))
}

/** The rest of the account that has an address. One still starting counts: Light never looks again by itself. */
export function agentsToAdd(agents: DesktopCloudAgent[], picks: DesktopCloudAgent[]): DesktopCloudAgent[] {
  return agents.filter(agent => agent.dashboardUrl && !picks.includes(agent))
}

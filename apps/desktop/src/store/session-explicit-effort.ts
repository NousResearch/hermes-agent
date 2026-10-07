import { isInheritedEffortSelection } from '@/lib/reasoning-effort'

import { $currentReasoningEffort, $defaultReasoningEffort } from './session'

// The composer effort to ship on `session.create`, or '' when it only mirrors
// the profile default. useHermesConfig seeds the composer from that default,
// so sending the seed as an explicit per-session override would (a) disable
// adaptive reasoning escalation for every ordinary new chat and (b) clobber
// per-model `agent.reasoning_overrides`. Only a distinct pick rides the wire;
// the gateway `/reasoning <level>` path stays the explicit force-baseline
// escape hatch (an explicit pick equal to the default is indistinguishable
// from the seed here, by design).
export function explicitEffortPick(): string {
  const effort = $currentReasoningEffort.get().trim()

  return isInheritedEffortSelection(effort, $defaultReasoningEffort.get()) ? '' : effort
}

import { $currentFastMode, $currentReasoningEffort, $currentReasoningEffortWire, $currentServiceTier } from './session'

/** Clear visible reasoning effort, service tier, and fast mode in memory while
 *  a session.resume preview is in flight, leaving persisted composer picks intact. */
export function resetComposerPreviewSettingsTransient(): void {
  $currentReasoningEffort.set('')
  $currentReasoningEffortWire.set('')
  $currentServiceTier.set('')
  $currentFastMode.set(false)
}

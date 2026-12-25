import { $activeSessionId, $freshDraftKey, $selectedStoredSessionId, getCurrentModelSource } from './session'

// Draft-scoped effort/speed edit state: survives config refreshes without pinning the model.
let draftOptionEditGeneration = 0
let draftOptionEdited = false

export const getDraftOptionEditGeneration = (): number => draftOptionEditGeneration
export const markDraftOptionEdited = (): void => {
  draftOptionEditGeneration += 1
  draftOptionEdited = true
}
export const clearDraftOptionEdits = (): void => {
  draftOptionEdited = false
}
export const shouldSeedDraftOptions = (gen: number, force: boolean): boolean => {
  if (draftOptionEditGeneration !== gen || (!force && (getCurrentModelSource() === 'manual' || draftOptionEdited))) {
    return false
  }
  if (force) {
    draftOptionEdited = false
  }
  return true
}
$activeSessionId.listen(clearDraftOptionEdits)
$selectedStoredSessionId.listen(clearDraftOptionEdits)
$freshDraftKey.listen(clearDraftOptionEdits)

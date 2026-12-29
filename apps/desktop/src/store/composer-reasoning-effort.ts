import { composerOwnerPick } from './composer-owner-pick'

// The old effort cache mixes config and runtime reports with user picks. Its
// provenance is unknowable, so only new deliberate picks enter this store.
const effort = composerOwnerPick('hermes.desktop.composer.reasoning-override.v1')

export const $composerReasoningEffort = effort.$pick
export const getComposerReasoningEffort = effort.get
export const getComposerReasoningGeneration = effort.getGeneration
export const getComposerReasoningScope = effort.getScope
export const getOwnerReasoningEffort = effort.getForOwner
export const setComposerReasoningEffort = effort.set
export const rescopeComposerReasoningEffort = effort.rescope
export const migrateComposerReasoningForProfile = effort.migrate
export const dropComposerReasoningForProfile = effort.drop

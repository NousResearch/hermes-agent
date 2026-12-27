import type { MemoryLayersTranslations } from './types_memory_layers'

// Settings > Memory & Context and Command Center > Maintenance (#145175).
export const enMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'Active memory provider',
  selectedProvider: 'Selected memory provider',
  selectedDesc: current => `Not active yet: sessions keep using ${current} until this choice is saved.`,
  builtinMemory: 'built-in memory only',
  noProvider: 'None — built-in memory only',
  noProviderDesc:
    'Hermes uses only the built-in layer below. Choose an external provider under Settings › Memory & Context to add one.',
  providerDesc: name => `${name} adds its own recall to every session, on top of the built-in layer.`,
  providerNotReadyDesc: name =>
    `${name} is the saved provider but adds no recall until it is ready. The built-in layer works either way.`,
  providerUnknownDesc: name => `${name} is the saved provider; Hermes couldn't read whether it is ready.`,
  statusUnavailable: 'Memory status unavailable',
  statusUnavailableDesc: "Couldn't read which memory provider is active or whether it is ready.",
  retry: 'Retry',
  status: {
    ready: 'ready',
    needs_config: 'needs setup',
    unavailable: 'unavailable',
    missing: 'not installed'
  },
  builtinLayer: 'Built-in layer',
  onByDefault: 'On by default',
  on: 'On',
  off: 'Off',
  onlyFile: file => `${file} only`,
  builtinDesc:
    'MEMORY.md and USER.md are Hermes’s own memory, separate from any external provider. Both load into sessions by default; the memory and user profile toggles in Settings › Memory & Context turn each off. A provider adds to this layer; it never replaces it.',
  pendingMemory: {
    title: 'Pending memory changes',
    description: 'Review the changes Hermes wants to save to memory before they take effect.',
    loading: 'Loading pending memory changes…',
    emptyTitle: 'No pending memory changes',
    emptyDescription: 'Hermes has nothing waiting for review. New memory writes appear here when approval is on.',
    originBackground: 'Background review',
    originForeground: 'Proposed edit',
    originUnknown: 'Memory change',
    targetMemory: 'Agent memory (MEMORY.md)',
    targetUser: 'Your profile (USER.md)',
    actionAdd: 'Add',
    actionEdit: 'Edit',
    actionRemove: 'Remove',
    before: 'Before',
    after: 'After',
    stale: 'Out of date',
    unpinned: 'Cannot verify',
    staleWhy:
      'The entry changed after this was proposed, so it cannot be applied as written. Discard it, then ask Hermes again.',
    unpinnedWhy: 'Hermes cannot find the entry this change was based on. Discard it, then ask Hermes again.',
    approve: 'Approve',
    discard: 'Discard',
    approveAll: 'Approve all',
    discardAll: 'Discard all',
    done: 'Done',
    retry: 'Retry',
    approvalGateOn: 'Approval gate: On',
    approvalGateOff: 'Approval gate: Off',
    loadFailed: "Couldn't load pending memory changes.",
    approveFailed: "Couldn't approve this change.",
    discardFailed: "Couldn't discard this change.",
    partialFailure: count =>
      `${count} change${count === 1 ? '' : 's'} could not be applied and ${count === 1 ? 'stays' : 'stay'} in the list.`,
    pendingRowDesc: count => `${count} change${count === 1 ? '' : 's'} waiting for review.`,
    pendingRowAction: 'Review',
    reviewChanges: 'Review changes'
  }
}

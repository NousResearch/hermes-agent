// The plugin authoring contract types; the SDK barrel re-exports them.

export type { ClearProfileBackendInput, SetProfileBackendInput } from './profile-backend'

export type {
  HermesPlugin,
  PetInteractInfo,
  PetInteraction,
  PetMessageTone,
  PetReactOptions,
  PetSayOptions,
  PetState,
  PluginAppActionId,
  PluginAppActionInfo,
  PluginContext,
  PluginContribution,
  PluginFileEntry,
  PluginFiles,
  PluginFilesResult,
  PluginFolder,
  PluginNativeNotificationInput,
  PluginNotificationAction,
  PluginOs,
  PluginPet,
  PluginPreview,
  PluginRestOptions,
  PluginRunActionResult,
  PluginSettingsPage,
  PluginSettingsSubpage,
  PluginStorage
} from '@/contrib/plugin'

export type { PluginWorkspaceOptions } from '@/contrib/types'

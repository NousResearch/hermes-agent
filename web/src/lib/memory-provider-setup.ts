import type { MemoryProviderConfig, MemoryProviderInfo, MemoryProviderSetupInfo } from "@/lib/api";

export function setupHasDetails(setup?: MemoryProviderSetupInfo): boolean {
  return Boolean(
    setup && (
      setup.external_dependencies?.length ||
      setup.python_dependencies_declared ||
      setup.pip_dependencies?.length ||
      setup.required_env?.length
    ),
  );
}

export function setupHasInstallableSteps(setup?: MemoryProviderSetupInfo): boolean {
  return Boolean(
    setup && (
      setup.external_dependencies?.some((dep) => dep.install) ||
      setup.python_dependencies_declared ||
      setup.pip_dependencies?.length
    ),
  );
}

/** A provider the list did not load yet; one that is turned off reads "unavailable" instead. */
export function isNotActiveYet(provider: MemoryProviderInfo): boolean {
  return Boolean(provider.not_loaded) && provider.status === "needs_config";
}

/** The provider as the open panel knows it: opening its settings checked the setup the list left alone. */
export function withOpenedSetup(
  provider: MemoryProviderInfo,
  config: MemoryProviderConfig | null,
): MemoryProviderInfo {
  return isNotActiveYet(provider) ? { ...provider, setup: config?.setup } : provider;
}

/** Whether to ask for credentials: a provider the list did not load may need none at all. */
export function needsCredentials(
  provider: MemoryProviderInfo,
  config: MemoryProviderConfig | null,
): boolean {
  if (provider.status !== "needs_config") return false;
  if (!isNotActiveYet(provider)) return true;
  return Boolean(
    config?.setup?.dependencies_installed && config.fields.some((field) => field.required && !field.is_set),
  );
}

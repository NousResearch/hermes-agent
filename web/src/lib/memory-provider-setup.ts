import type {
  MemoryProviderConfig,
  MemoryProviderField,
  MemoryProviderSetupResponse,
} from "@/lib/api";

export interface MemoryProviderExternalDependency {
  name: string;
  install: string;
  check: string;
}

export interface MemoryProviderSetupInfo {
  pip_dependencies: string[];
  python_dependencies_declared?: boolean;
  external_dependencies: MemoryProviderExternalDependency[];
  required_env: string[];
  dependencies_installed: boolean;
  /** Why `plugins.disabled` keeps this provider off; its dependencies were then not checked. */
  parked_notice?: string | null;
}

export interface MemoryProviderInfo {
  name: string;
  description: string;
  available: boolean;
  configured: boolean;
  status: "ready" | "needs_config" | "unavailable" | "missing";
  setup?: MemoryProviderSetupInfo;
  /** Listed without loading it: its real readiness comes from its settings, once opened. */
  not_loaded?: boolean;
}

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

/** The provider as the open panel knows it: opening its settings checked the setup the list left alone.
 *  Until its own settings arrive, `config` is still the previously selected provider's and does not count.
 *  The list does know that a provider is turned off, so that notice stays. */
export function withOpenedSetup(
  provider: MemoryProviderInfo,
  config: MemoryProviderConfig | null,
): MemoryProviderInfo {
  if (!provider.not_loaded || provider.setup?.parked_notice) return provider;
  return { ...provider, setup: config?.name === provider.name ? config.setup : undefined };
}

/** The open settings after a setup run of the same provider, with the dependency state it left. */
export function withSetupResult(
  config: MemoryProviderConfig | null,
  result: MemoryProviderSetupResponse,
): MemoryProviderConfig | null {
  return config?.name === result.provider && result.status?.setup
    ? { ...config, setup: result.status.setup }
    : config;
}

/** Whether the form shows a field, given the values entered so far. */
export function fieldIsVisible(field: MemoryProviderField, values: Record<string, unknown>): boolean {
  if (!field.when) return true;
  return Object.entries(field.when).every(([key, expected]) => {
    const current = values[key];
    return String(current ?? "") === String(expected);
  });
}

/** Whether to ask for credentials: a provider the list did not load may need none at all, and a field the
 *  form does not show for the entered `values` is not missing. */
export function needsCredentials(
  provider: MemoryProviderInfo,
  config: MemoryProviderConfig | null,
  values: Record<string, unknown>,
): boolean {
  if (provider.status !== "needs_config") return false;
  if (!isNotActiveYet(provider)) return true;
  if (config?.name !== provider.name) return false;
  return Boolean(
    config.setup?.dependencies_installed &&
    config.fields.some((field) => field.required && !field.is_set && fieldIsVisible(field, values)),
  );
}

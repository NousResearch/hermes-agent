/**
 * Plugin SDK `switchProfile`: the sidebar profile switcher's own setter,
 * offered to tab plugins so they never write `history` or `?profile=`.
 *
 * `ProfileProvider` owns the scope, so it registers its context value here
 * while mounted and the SDK call forwards to it.
 */

import type { ProfileContextValue } from "@/contexts/profile-context";

let scope: ProfileContextValue | null = null;

/** Called by `ProfileProvider`; returns the unregister fn. */
export function registerProfileScope(next: ProfileContextValue): () => void {
  scope = next;
  return () => {
    scope = null;
  };
}

/**
 * `window.__HERMES_PLUGIN_SDK__.switchProfile`. Only a name from the
 * dashboard's profile list is accepted, so no path or URL gets through.
 */
export async function switchProfile(name: string): Promise<void> {
  if (!scope) throw new Error("switchProfile: the profile scope is not ready");
  if (!scope.profiles.includes(name)) {
    throw new Error(`Unknown profile: ${String(name)}`);
  }
  // The switcher stores the dashboard's own profile as "".
  const next = name === scope.currentProfile ? "" : name;
  if (next !== scope.profile) scope.setProfile(next);
}

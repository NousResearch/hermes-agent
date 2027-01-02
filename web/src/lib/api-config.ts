import { appendProfileParam } from "./api-session-query";

/** Each form saves against the include mode of its own read. Legacy callers omit it. */
export function createConfigApi(
  fetchJSON: <T>(path: string, init?: RequestInit) => Promise<T>,
  getManagementProfile: () => string,
) {
  return {
    getConfigForEdit: (profile = getManagementProfile()) =>
      fetchJSON<{ config: Record<string, unknown>; using_includes: boolean }>(
        appendProfileParam("/api/config?for_edit=true", profile),
      ),
    getConfig: (profile = getManagementProfile()) =>
      fetchJSON<Record<string, unknown>>(appendProfileParam("/api/config", profile)),
    saveConfig: (config: Record<string, unknown>, profile = getManagementProfile(), expectIncludes?: boolean) => {
      const path = expectIncludes === undefined ? "/api/config" : `/api/config?expect_includes=${expectIncludes}`;
      return fetchJSON<{ ok: boolean }>(appendProfileParam(path, profile), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config }),
      });
    },
    getConfigRaw: (profile = getManagementProfile()) =>
      fetchJSON<{ yaml: string; path?: string }>(
        appendProfileParam("/api/config/raw", profile),
      ),
    saveConfigRaw: (yaml_text: string, profile = getManagementProfile()) =>
      fetchJSON<{ ok: boolean }>(appendProfileParam("/api/config/raw", profile), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml_text }),
      }),
  };
}

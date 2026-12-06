import type { ProfileInfo } from "./api";

/** Receipt returned by the dashboard's POST /api/profiles endpoint. */
export interface ProfileCreateResponse {
  ok: boolean;
  name: string;
  path: string;
  model_set?: boolean;
  warnings?: string[];
  mcp_written?: number;
  skills_disabled?: number;
  hub_installs?: Array<{ identifier: string; pid: number | null }>;
}

/** Where GET /api/profiles read its rows: the canonical registry or the filesystem fallback. */
export type ProfilesSource = "canonical" | "filesystem_fallback";

/** GET /api/profiles envelope: the rows plus the provenance of the listing. */
export interface ProfilesResponse {
  profiles: ProfileInfo[];
  provenance: {
    source: ProfilesSource;
    degraded: boolean;
  };
}

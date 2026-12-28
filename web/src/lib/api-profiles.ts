import type { ProfileInfo } from "./api-types";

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

/** A profile whose delete did not finish: its files remain, so `hermes profile list` shows it as delete incomplete. */
export interface UnfinishedProfileDelete {
  /** How to finish the delete or keep the profile (CLI commands). */
  message: string;
  name: string;
  path: string;
}

/** GET /api/profiles. `unfinished_deletes` is absent on older backends. */
export interface ProfilesResponse {
  profiles: ProfileInfo[];
  unfinished_deletes?: UnfinishedProfileDelete[];
}

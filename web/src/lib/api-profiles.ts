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

export interface ActiveProfileInfo {
  active: string;
  current: string;
}

export interface ProfileDescribeAutoResult {
  ok: boolean;
  reason: string;
  description: string | null;
  description_auto: boolean;
}

export interface ProfileInfo {
  name: string;
  path: string;
  is_default: boolean;
  model: string | null;
  provider: string | null;
  has_env: boolean;
  skill_count: number;
  gateway_running: boolean;
  description: string;
  description_auto: boolean;
  display_name?: string;
  distribution_name: string | null;
  distribution_version: string | null;
  distribution_source: string | null;
  has_alias: boolean;
}

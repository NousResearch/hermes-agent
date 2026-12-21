/** Mixture-of-Agents preset types for `/api/model/moa`, re-exported from `./api`. */

export interface MoaModelSlot {
  provider: string;
  model: string;
  /** Optional per-slot reasoning effort — round-tripped, not edited here. */
  reasoning_effort?: string;
  enabled?: boolean;
  /** Reference slots only: strength note the triage model reads — round-tripped, not edited here. */
  description?: string;
}

/** Preset `triage` block: the fast model that picks a turn's advisors — round-tripped, not edited here. */
export interface MoaTriageSlot {
  provider: string;
  model: string;
  reasoning_effort?: string;
  timeout?: number | null;
  enabled?: boolean;
}

export interface MoaConfigResponse {
  default_preset: string;
  active_preset: string;
  presets: Record<string, {
    reference_models: MoaModelSlot[];
    aggregator: MoaModelSlot;
    reference_temperature: number;
    aggregator_temperature: number;
    reference_timeout: number | null;
    /** Seconds after which the fan-out proceeds with the advisors that answered — round-tripped. */
    reference_deadline?: number | null;
    triage?: MoaTriageSlot | null;
    degraded_reference_policy: "loud" | "silent";

    /** Fan-out cadence (user_turn default | per_iteration | every_n:N) — round-tripped. */
    fanout?: string;
    enabled: boolean;
  }>;
  reference_models: MoaModelSlot[];
  aggregator: MoaModelSlot;
  reference_temperature: number;
  aggregator_temperature: number;
  reference_timeout: number | null;
  degraded_reference_policy: "loud" | "silent";

  enabled: boolean;
}

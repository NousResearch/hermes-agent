import {
  DEFAULT_REASONING_EFFORT,
  type ModelOptionsResult,
  REASONING_EFFORT_VALUES,
  type ReasoningEffortValue,
} from "@hermes/shared";

/**
 * Pure reasoning-effort helpers shared by the dashboard ReasoningPicker.
 *
 * Kept DOM-free so the node-environment vitest harness can cover the
 * resolution logic without loading React or the UI kit.
 *
 * Values come from @hermes/shared (hermes_constants.VALID_REASONING_EFFORTS
 * plus `none`, thinking-off). An empty/unset config value means the Hermes
 * default.
 */

export interface EffortOption {
  value: string;
  label: string;
}

const EFFORT_LABELS: Record<ReasoningEffortValue, string> = {
  none: "Off (no thinking)",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra High",
  max: "Max",
  ultra: "Ultra",
  persistent: "Persistent",
};

/** `none` first, then the eight levels ascending — the shared value order. */
export const EFFORT_OPTIONS: ReadonlyArray<EffortOption> = REASONING_EFFORT_VALUES.map(
  (value) => ({ value, label: EFFORT_LABELS[value] }),
);

/** The picker's rows: GPT-6.3 Astra's `persistent` mode only when the backend
 *  marks the main model's route `persistent_reasoning` (or it is already saved,
 *  so the select never blanks on the value the config holds). */
export function effortOptionsFor(
  persistentOffered: boolean,
  current = "",
): ReadonlyArray<EffortOption> {
  return EFFORT_OPTIONS.filter(
    (opt) =>
      opt.value !== "persistent" || persistentOffered || current === "persistent",
  );
}

/** `capabilities.persistent_reasoning` for the main model in a `/api/model/options`
 *  answer: the backend signal only, never inferred from the slug. A `-900k`
 *  pick the row does not list answers with its base model. */
export function persistentOfferedIn(
  options: ModelOptionsResult | null | undefined,
  provider: string,
  model: string,
): boolean {
  if (!options || !provider || !model) return false;
  const row = options.providers?.find(
    (p) => p.slug === provider || p.name === provider || p.aliases?.includes(provider),
  );
  const caps = row?.capabilities;
  if (!caps) return false;
  const own = caps[model];
  if (own) return own.persistent_reasoning === true;
  const base = model.toLowerCase().endsWith("-900k") ? model.slice(0, -5) : "";
  return base ? caps[base]?.persistent_reasoning === true : false;
}

export const VALID_EFFORTS: ReadonlySet<string> = new Set(REASONING_EFFORT_VALUES);

/** Normalize a raw `agent.reasoning_effort` config value to a selectable
 *  option. Empty/unknown → `medium` (Hermes' default when unset). */
export function normalizeEffort(raw: unknown): string {
  const value = String(raw ?? "").trim().toLowerCase();
  if (!value) return DEFAULT_REASONING_EFFORT;
  return VALID_EFFORTS.has(value) ? value : DEFAULT_REASONING_EFFORT;
}

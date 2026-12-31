import { DEFAULT_REASONING_EFFORT, REASONING_EFFORTS, type ReasoningEffort } from '@hermes/shared'

import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  dropdownMenuRow,
  dropdownMenuSectionLabel,
  DropdownMenuSeparator,
  DropdownMenuSubContent
} from '@/components/ui/dropdown-menu'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import { contextBudgetLabel } from '@/lib/context-variant'
import { isThinkingEnabled, reasoningEffortClamp, resolveReasoningEffort } from '@/lib/reasoning-effort'
import type { DeferredModelPick } from '@/store/composer-queued-pick'

// Hermes' real reasoning levels live in lib/reasoning-effort; `none` is owned
// by the Thinking toggle, not the radio.

/** The radio's levels: only the model's declared ones when it declares any
 *  (#164122: a template that rejects `medium` never offers it), else all.
 *  `persistent` stays hidden unless the model/route explicitly offers it (#168388). */
export function declaredEffortChoices(
  levels?: readonly string[] | null,
  persistentSupported = false
): readonly ReasoningEffort[] {
  const base = levels?.length ? REASONING_EFFORTS.filter(value => levels.includes(value)) : REASONING_EFFORTS

  return persistentSupported ? base : base.filter(value => value !== 'persistent')
}

/** The radio row to mark: a level the model does not offer (the unset `medium` default on a
 *  low/high model) marks the level the route sends for it, so the radio agrees with "Med→Low". */
export function checkedEffortChoice(effort: string, wire: string | undefined, choices: readonly string[]): string {
  return !choices.includes(effort) && wire && choices.includes(wire) ? wire : effort
}

/** How "fast" is achieved for a given model — two different mechanisms:
 *  - `param`: the Anthropic/OpenAI `speed=fast` request parameter.
 *  - `variant`: a separate `…-fast` sibling model selected via the model field.
 */
export type FastControl =
  | { kind: 'none' }
  | { kind: 'param'; on: boolean; canEnable?: boolean }
  | { kind: 'variant'; baseId: string; fastId: string; on: boolean }

/** OpenAI Daybreak: one profile-wide switch the owning surface writes (`agent.daybreak`). */
export interface DaybreakControl {
  on: boolean
  set: (on: boolean) => void
}

/** Codex's large-context opt-in: a `…-900k` sibling id, swapped like a `variant` fast
 *  model. `tokens` is this account's real budget for it when the backend knows it. */
export interface ContextControl {
  baseId: string
  contextId: string
  on: boolean
  tokens?: number | null
}

/** The family's large-context toggle, or undefined when it has no `…-900k` sibling.
 *  `activeId` is the session's model when this family is the active one. */
export function resolveContextControl(
  family: { contextId?: string | null; id: string },
  activeId: null | string,
  capabilities?: Record<string, { context_window?: number | null }> | null
): ContextControl | undefined {
  if (!family.contextId) {
    return undefined
  }

  return {
    baseId: family.id,
    contextId: family.contextId,
    on: activeId === family.contextId,
    tokens: capabilities?.[family.contextId]?.context_window
  }
}

/** Resolve the fast mechanism for a model: prefer the speed=fast parameter
 *  when the backend supports it, else fall back to a `…-fast` sibling model. */
export function resolveFastControl(
  model: string,
  providerModels: readonly string[],
  paramSupported: boolean,
  currentFastMode: boolean
): FastControl {
  if (paramSupported) {
    return { kind: 'param', on: currentFastMode }
  }

  if (/-fast$/i.test(model)) {
    const baseId = model.replace(/-fast$/i, '')

    // Only a toggle if there's a base to switch back to; otherwise it's a
    // standalone fast model with no "off" state.
    return providerModels.includes(baseId) ? { kind: 'variant', baseId, fastId: model, on: true } : { kind: 'none' }
  }

  const fastId = `${model}-fast`

  if (providerModels.includes(fastId)) {
    return { kind: 'variant', baseId: model, fastId, on: false }
  }

  // Fast isn't natively offered here, but if the session still has the speed
  // param on (carried over from a previous model), expose the toggle so it can
  // be turned off rather than stranded.
  if (currentFastMode) {
    return { kind: 'param', on: true, canEnable: false }
  }

  return { kind: 'none' }
}

interface ModelEditSubmenuProps {
  /** Whether this model can turn thinking off. False on reasoning-mandatory
   *  routes, whose upstream rejects a disable — the toggle is hidden rather
   *  than offered as a control that silently does nothing. */
  canDisableReasoning?: boolean
  /** Present only on models whose provider lists a `…-900k` large-context sibling. */
  contextControl?: ContextControl
  /** Present only on models this account's Codex catalog lists for Daybreak. */
  daybreak?: DaybreakControl
  /** What an unset row inherits: the model's configured level, else the profile default.
   *  Passed in (not read from a store) so this submenu stays pure. */
  defaultEffort: string
  /** This row's effective reasoning effort (live for the active model, else its
   *  preset) — the submenu shows and edits from this, never the raw session. */
  effort: string
  /** Gateway-reported level the route actually sends for `effort` (active row
   *  only; '' = unknown). A clamped pick is spelled out on its radio row. */
  effortWire?: string
  /** The levels this model declares it accepts (`capabilities.reasoning_efforts`,
   *  the same list the request builder clamps to). Absent/empty = the full ladder. */
  effortLevels?: readonly string[] | null
  /** How fast mode is offered for this model (param toggle vs. variant swap). */
  fastControl: FastControl
  serviceTier?: string
  ultrafastSupported?: boolean
  /** Whether this row's model is the active one. */
  isActive: boolean
  /** This row's model id. */
  model: string
  /** Switch to a specific model id (used to swap base ⇄ -fast variant). */
  onSelectModel: (model: string, awaitOutcome?: boolean) => Promise<boolean | void | DeferredModelPick> | void
  /** Report an option change. This submenu is PURE: it never writes to a
   *  session, a preset store, or the gateway itself — the owning surface's
   *  controller decides what an edit means. That's what lets the same submenu
   *  drive a live chat session and a detached per-task override.
   *  `rememberOnly`: keep it for the next pick of this model, write nothing to the chat. */
  onSetOptions: (patch: { effort?: string; fast?: boolean; serviceTier?: string }, rememberOnly?: boolean) => void
  /** Whether this model/route offers Persistent reasoning mode (#168388). */
  persistentSupported?: boolean
  /** The profile's default effort: what Thinking turns on to when the row's own default is Off. */
  profileEffort: string
  /** This row's provider slug. */
  provider: string
  /** Whether this model supports reasoning effort. */
  reasoning: boolean
}

export function ModelEditSubmenu(props: ModelEditSubmenuProps) {
  // The panel mounts one of these per model row; only the hovered row's
  // submenu is ever open. Keep this wrapper hook-free and render the body as
  // a CHILD of SubContent so Radix's Presence gate leaves it unrendered until
  // the sub actually opens — eagerly running the body's hooks/JSX for every
  // row made opening the menu itself lag on large catalogs.
  return (
    <DropdownMenuSubContent className="w-52 p-0" data-model-picker-surface="true" sideOffset={4}>
      <ModelOptionsContent {...props} />
    </DropdownMenuSubContent>
  )
}

/** The options rows themselves, container-free: the catalog mounts them in a
 *  per-row submenu, the composer's reasoning pill in its own top-level menu. */
export function ModelOptionsContent({
  canDisableReasoning,
  contextControl,
  daybreak,
  defaultEffort,
  effort,
  effortLevels,
  effortWire,
  fastControl,
  serviceTier,
  ultrafastSupported = false,
  isActive,
  onSelectModel,
  onSetOptions,
  persistentSupported = false,
  profileEffort,
  reasoning
}: ModelEditSubmenuProps) {
  const { t } = useI18n()
  const copy = t.shell.modelOptions

  const effortValue = resolveReasoningEffort(effort, defaultEffort)
  const clamp = reasoningEffortClamp(effortValue, effortWire)
  const thinkingOn = isThinkingEnabled(effort, defaultEffort)
  const thinkingOnEffort =
    [defaultEffort, profileEffort].find(level => isThinkingEnabled(level)) ?? DEFAULT_REASONING_EFFORT
  const showThinkingToggle = reasoning && canDisableReasoning !== false
  const effortChoices = declaredEffortChoices(effortLevels, persistentSupported)
  const checkedEffort = checkedEffortChoice(effortValue, clamp?.wire, effortChoices)

  const setFast = async (enabled: boolean) => {
    if (fastControl.kind === 'variant') {
      // Fast is a separate model id, so the swap IS the setting: these routes refuse a speed
      // setting (`fast_unavailable`). An inactive row only remembers the choice; a swap that was
      // declined, failed or replaced remembers nothing. The answer can come from a dialog after this
      // menu closed.
      if (isActive) {
        const result = await onSelectModel(enabled ? fastControl.fastId : fastControl.baseId, true)

        if (
          result === false ||
          (typeof result === 'object' &&
            result !== null &&
            (!result.accepted || (result.committed && !(await result.committed))))
        ) {
          return
        }
      }

      onSetOptions({ fast: enabled }, true)

      return
    }

    if (fastControl.kind === 'param') {
      onSetOptions({ fast: enabled })
    }
  }

  const hasFast = fastControl.kind !== 'none'
  const unsupportedSpeed = fastControl.kind === 'param' && fastControl.canEnable === false
  const ultrafastOn = ultrafastSupported && serviceTier === 'ultrafast'

  const fastOn =
    fastControl.kind === 'none'
      ? false
      : fastControl.kind === 'variant'
        ? fastControl.on
        : fastControl.on && serviceTier !== 'ultrafast'

  return !hasFast && !ultrafastSupported && !daybreak && !contextControl && !reasoning ? (
    <div className="px-2.5 py-3 text-xs text-(--ui-text-tertiary)">{copy.noOptions}</div>
  ) : (
    <>
      <DropdownMenuLabel className={dropdownMenuSectionLabel} data-model-picker-heading="true">
        {copy.options}
      </DropdownMenuLabel>
      {showThinkingToggle ? (
        <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
          {copy.thinking}
          <Switch
            checked={thinkingOn}
            className="ml-auto"
            onCheckedChange={checked => onSetOptions({ effort: checked ? thinkingOnEffort : 'none' })}
            size="xs"
          />
        </DropdownMenuItem>
      ) : null}
      {unsupportedSpeed ? (
        <DropdownMenuItem
          className={dropdownMenuRow}
          onSelect={event => {
            event.preventDefault()
            onSetOptions({ serviceTier: 'normal' })
          }}
        >
          {copy.useStandardSpeed}
        </DropdownMenuItem>
      ) : hasFast ? (
        <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
          {copy.fast}
          <Switch aria-label={copy.fast} checked={fastOn} className="ml-auto" onCheckedChange={checked => void setFast(checked)} size="xs" />
        </DropdownMenuItem>
      ) : null}
      {ultrafastSupported ? (
        <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
          {copy.ultrafast}
          <Switch
            aria-label={copy.ultrafast}
            checked={ultrafastOn}
            className="ml-auto"
            onCheckedChange={checked => onSetOptions({ serviceTier: checked ? 'ultrafast' : 'normal' })}
            size="xs"
          />
        </DropdownMenuItem>
      ) : null}
      {daybreak ? (
        <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
          {copy.daybreak}
          <Switch
            aria-label={copy.daybreak}
            checked={daybreak.on}
            className="ml-auto"
            onCheckedChange={daybreak.set}
            size="xs"
          />
        </DropdownMenuItem>
      ) : null}
      {contextControl ? (
        <DropdownMenuItem className={dropdownMenuRow} onSelect={event => event.preventDefault()}>
          {copy.extendedContext(contextBudgetLabel(contextControl.tokens))}
          <Switch
            aria-label={copy.extendedContext(contextBudgetLabel(contextControl.tokens))}
            checked={contextControl.on}
            className="ml-auto"
            // A different model id, so the swap goes through the same session-scoped
            // select a `…-fast` variant uses; on an inactive row it picks that variant.
            onCheckedChange={checked => void onSelectModel(checked ? contextControl.contextId : contextControl.baseId)}
            size="xs"
          />
        </DropdownMenuItem>
      ) : null}
      {reasoning ? (
        <>
          <DropdownMenuSeparator className="mx-0" />
          <DropdownMenuLabel className={dropdownMenuSectionLabel} data-model-picker-heading="true">
            {copy.effort}
          </DropdownMenuLabel>
          <DropdownMenuRadioGroup onValueChange={value => onSetOptions({ effort: value })} value={checkedEffort}>
            {effortChoices.map(value => (
              <DropdownMenuRadioItem
                className={dropdownMenuRow}
                key={value}
                onSelect={event => event.preventDefault()}
                value={value}
              >
                {clamp?.effort === value ? `${copy[value]} (${copy.sendsOnRoute(copy[clamp.wire])})` : copy[value]}
              </DropdownMenuRadioItem>
            ))}
          </DropdownMenuRadioGroup>
        </>
      ) : null}
    </>
  )
}

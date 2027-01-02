import { useStore } from '@nanostores/react'

import { useSessionView } from '@/app/chat/session-view'
import {
  DropdownMenuItem,
  DropdownMenuLabel,
  dropdownMenuRow,
  DropdownMenuSeparator
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { contextPickBase } from '@/lib/context-variant'
import { catalogProviderMatches, currentModelCapabilities, persistentReasoningOffered } from '@/lib/model-options'
import { displayModelName } from '@/lib/model-status-label'
import { collapseModelFamilies, familyModelIds } from '@/store/model-visibility'
import { usePortalShell } from '@/store/shell-variant'

import { ModelOptionsContent, resolveContextControl, resolveFastControl } from './model-edit-submenu'
import { formatModelPickerCopy, modelPickerCopy } from './model-picker/copy'
import { type ModelMenuHostProps, useModelMenuController } from './use-model-menu-controller'
/**
 * The composer's reasoning menu: the same options rows the catalog shows per
 * model row (Thinking / Fast / Effort), opened directly for the ACTIVE model
 * from its own pill. Same controller as the model menu, so an edit here and an
 * edit in the catalog submenu are one code path — session write, preset,
 * optimistic store, rollback.
 */
export function ReasoningMenuPanel(props: ModelMenuHostProps) {
  const { locale, t } = useI18n()
  const portal = usePortalShell()
  const view = useSessionView()
  const currentModel = useStore(view.$model)
  const { controller, defaultEffort, modelOptions, profileEffort } = useModelMenuController(props)
  const { model, provider } = controller.current
  const caps = currentModelCapabilities(modelOptions.data, provider, model)

  if (!model) {
    return (
      <DropdownMenuItem className={dropdownMenuRow} disabled>
        {t.shell.modelOptions.noOptions}
      </DropdownMenuItem>
    )
  }

  // The catalog's provider row is what gates fast; the live model id (which
  // may be the `-fast` sibling) decides which way the variant toggle points.
  const providerRow = modelOptions.data?.providers?.find(p => catalogProviderMatches(p, provider))
  const providerModels = providerRow?.models ?? []
  const liveModel = currentModel || model
  const family = collapseModelFamilies(providerRow).find(f => familyModelIds(f).includes(liveModel))

  const row = { isActive: true, model, provider }
  const modelName = displayModelName(contextPickBase(liveModel) ?? liveModel)
  const pickerCopy = modelPickerCopy(locale)

  return (
    <>
      {portal ? (
        <>
          <DropdownMenuLabel
            className="truncate"
            data-model-picker-heading="context"
            data-slot="reasoning-menu-context"
          >
            {formatModelPickerCopy(pickerCopy.effortForModel, { model: modelName })}
          </DropdownMenuLabel>
          <DropdownMenuSeparator className="mx-0" />
        </>
      ) : null}
      <ModelOptionsContent
        canDisableReasoning={caps?.can_disable_reasoning ?? undefined}
        contextControl={family ? resolveContextControl(family, liveModel, providerRow?.capabilities) : undefined}
        defaultEffort={defaultEffort}
        effort={controller.current.effort}
        effortLevels={caps?.reasoning_efforts}
        effortPending={controller.current.effortPending}
        effortWire={controller.current.effortWire}
        fastControl={resolveFastControl(
          liveModel,
          providerModels,
          caps?.fast ?? false,
          controller.current.fast
        )}
        isActive
        model={model}
        onSelectModel={(nextModel, awaitOutcome) => controller.select(nextModel, provider, undefined, awaitOutcome)}
        onSetOptions={(patch, rememberOnly) =>
          // Remembered on the base id, where the model menu's one row per family reads it.
          controller.setOptions(
            patch,
            rememberOnly
              ? { isActive: false, model: family?.id ?? model, provider: providerRow?.slug ?? provider }
              : row
          )
        }
        persistentSupported={persistentReasoningOffered(providerRow?.capabilities, liveModel)}
        profileEffort={profileEffort}
        provider={provider}
        reasoning={caps?.reasoning ?? true}
        serviceTier={controller.current.serviceTier}
        ultrafastSupported={caps?.ultrafast ?? false}
      />
    </>
  )
}

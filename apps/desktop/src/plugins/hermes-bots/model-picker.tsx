/**
 * The bot's model field — Bot Mode's half of the composer's model picker.
 *
 * The MENU is not ours: `ModelCatalogMenu` from the SDK is the same component
 * the chat composer renders, so search, favorites, the Edit Models shortlist
 * and the "only configured providers" rule behave identically here. What
 * differs is what a selection MEANS — the controller below stages a
 * `{provider, model}` pair for the dialog's Save instead of switching a live
 * session.
 *
 * Shared by the advanced profile editor and the create dialog.
 */

import {
  Button,
  cn,
  Codicon,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  dropdownMenuRow,
  DropdownMenuTrigger,
  Input,
  ModelCatalogMenu,
  ModelMenuCloseContext,
  type ModelMenuController,
  useI18n,
  usePortalShell
} from '@hermes/plugin-sdk'
import { useState } from 'react'

import { labeled } from './dialog-parts'
import { useBots } from './i18n'
import { backendTargetProfile, requestForBot, resolveBotConnectionRoute } from './routing'
import type { RosterRow } from './types'

// #95279: the picker's catalog read rides the BOT's own socket — a lazily
// dialed second backend that can wedge (cold pool spawn, dropped remote hop)
// without the primary socket ever noticing. Bound every attempt so the menu
// reports the failure instead of showing its loading rows forever.
const MODEL_OPTIONS_SETTLE_MS = 20000

function boundedModelOptionsFetch<T>(fetch: Promise<T>): Promise<T> {
  let timerId: number | undefined

  const deadline = new Promise<never>((_, reject) => {
    timerId = window.setTimeout(() => {
      reject(
        new Error(
          `model.options did not answer within ${Math.round(MODEL_OPTIONS_SETTLE_MS / 1000)}s (#95279 settle guard)`
        )
      )
    }, MODEL_OPTIONS_SETTLE_MS)
  })

  return Promise.race([fetch, deadline]).finally(() => window.clearTimeout(timerId))
}

/** The two fields a profile pins for its model. Both empty = inherit. */
interface ModelSelection {
  model: string
  provider: string
}

interface ModelPickerProps {
  /** Whose catalog to list: the bot being edited, or the clone source of one being created. */
  bot: Pick<RosterRow, 'name'> & Partial<RosterRow>
  onChange: (next: ModelSelection) => void
  value: ModelSelection
}

export function ModelPicker({ bot, value, onChange }: ModelPickerProps) {
  const b = useBots()
  const { t } = useI18n()
  const portal = usePortalShell()
  const [open, setOpen] = useState(false)
  // Free text is only ever the user's choice. A saved pair the catalog does
  // not list still reads correctly on the trigger, so nothing forces this form.
  const [manualEntry, setManualEntry] = useState(false)

  // Render path: an orphaned row resolves to no route here and only fails,
  // inside the menu, when its catalog is requested.
  const route = resolveBotConnectionRoute(bot).route

  const inherited = !value.model.trim() && !value.provider.trim()

  const controller: ModelMenuController = {
    // `profiles.configure` pins a model and nothing else, so the menu must not
    // offer effort or speed controls whose edits this form would drop. A
    // `…-fast` sibling is another model id, though: its Fast switch stays.
    allowEffort: false,
    allowFastVariant: true,
    allowSpeed: false,
    applyPreset: () => undefined,
    current: { effort: '', fast: false, model: value.model, provider: value.provider },
    presetFor: () => ({}),
    select: (model, provider) => onChange({ model, provider }),
    // The Fast switch on a row that isn't the current pick: the menu leaves
    // the swap to the controller, and in this form flipping it picks that id.
    // On the current row the menu swaps the model itself, through `select`.
    setOptions: (patch, row) => {
      if (patch.fast !== undefined && !row.isActive) {
        onChange({ model: patch.fast ? `${row.model}-fast` : row.model, provider: row.provider })
      }
    }
  }

  if (manualEntry) {
    return (
      <div className="flex flex-col gap-2">
        <div className="grid grid-cols-2 gap-2.5">
          {labeled(
            b.editor.providerCustom,
            <Input
              onChange={event => onChange({ ...value, provider: event.target.value })}
              placeholder="omnirouter / inferx / 9router"
              value={value.provider}
            />
          )}
          {labeled(
            b.editor.modelCustom,
            <Input
              onChange={event => onChange({ ...value, model: event.target.value })}
              placeholder="antigravity/gemini-3.6-flash-high"
              value={value.model}
            />
          )}
        </div>
        <Button
          className="h-6 self-start text-xs text-(--ui-text-tertiary)"
          onClick={() => setManualEntry(false)}
          size="sm"
          variant="ghost"
        >
          {b.editor.backToModelList}
        </Button>
      </div>
    )
  }

  return labeled(
    t.settings.model.model,
    <DropdownMenu modal={!portal} onOpenChange={setOpen} open={open}>
      <DropdownMenuTrigger asChild>
        <Button
          className={cn(
            'h-8 w-full justify-between gap-2 px-2.5 text-[0.75rem] font-normal',
            inherited && 'text-(--ui-text-tertiary)'
          )}
          type="button"
          variant="outline"
        >
          <span className="min-w-0 truncate">
            {inherited ? b.editor.inheritLaunch : [value.provider, value.model].filter(Boolean).join(': ')}
          </span>
          <Codicon className="shrink-0 opacity-50" name="chevron-down" size="0.7rem" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-80 p-0">
        <ModelMenuCloseContext.Provider value={() => setOpen(false)}>
          <ModelCatalogMenu
            controller={controller}
            footer={
              <>
                <DropdownMenuItem
                  className={cn(dropdownMenuRow, 'text-(--ui-text-tertiary)')}
                  disabled={inherited}
                  onSelect={() => onChange({ model: '', provider: '' })}
                >
                  <Codicon name="discard" size="0.75rem" />
                  {b.editor.inheritLaunch}
                </DropdownMenuItem>
                <DropdownMenuItem
                  className={cn(dropdownMenuRow, 'text-(--ui-text-tertiary)')}
                  onSelect={() => setManualEntry(true)}
                >
                  <Codicon name="edit" size="0.75rem" />
                  {b.editor.enterManually}
                </DropdownMenuItem>
              </>
            }
            ownerConnectionId={route?.connectionId}
            profile={backendTargetProfile(route, bot.name)}
            request={<T,>(method: string, params?: Record<string, unknown>) =>
              boundedModelOptionsFetch(requestForBot<T>(bot, method, params))
            }
            // Each attempt is already bounded at 20s: retrying would hold the
            // error back for every attempt plus backoff (#95279).
            retry={false}
          />
        </ModelMenuCloseContext.Provider>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

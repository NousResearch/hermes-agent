/**
 * Edit Profile: appearance, title, description, and the advanced profile
 * config disclosure for an existing bot.
 */

import {
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DisclosureCaret,
  DiskChangedNotice,
  host,
  Input,
  queryClient,
  Textarea,
  useI18n,
  useValue
} from '@hermes/plugin-sdk'
import { useState } from 'react'

import { botAppearance } from './avatar'
import { AvatarEditorPreview, AvatarPicker } from './avatar-picker'
import { $botMeta, botSelectionKey, ROSTER_KEY, saveBotMeta } from './data'
import { AGENT_DIALOG_CLASS, labeled } from './dialog-parts'
import { editedLook, type EditProfileLook } from './edit-profile-look'
import { useBots } from './i18n'
import { displayName, heldOrRowTitle } from './labels'
import { AdvancedProfileConfig, applyAdvancedConfig, emptyAdvancedState, newerSoul } from './profile-config'
import { botRosterMeta, requestForBot } from './routing'
import type { AvatarAppearance, RosterRow } from './types'

// ── edit profile dialog ──────────────────────────────────────────────────────

/** AvatarAppearance, minus the `image` guarantee — the dialog's no-bot fallback
 *  literal doesn't supply one. See the TODO in EditProfileDialog. */
interface EditProfileAppearance extends Omit<AvatarAppearance, 'image'> {
  image?: null | string
}
interface EditProfileDialogProps {
  bot: null | RosterRow
  onClose: () => void
  open: boolean
}

/** The dialog scrolls under a sticky footer, which would cover a notice that appears at the end of it. */
const revealNotice = (node: HTMLDivElement | null) => node?.scrollIntoView?.({ block: 'center' })

export function EditProfileDialog({ bot, open, onClose }: EditProfileDialogProps) {
  const { t } = useI18n()
  const b = useBots()
  const metaAll = useValue($botMeta)
  const meta = bot ? botRosterMeta(bot, metaAll) : null

  // TODO(bot-mode-types): the no-bot fallback omits `image`, which the state
  // seeding below reads — `appearance.image` is undefined on that branch, so
  // this is NOT an AvatarAppearance. Harmless today only because the component
  // returns null a few lines down when `bot` is null, so the seeded value is
  // thrown away before anything renders.
  const appearance: EditProfileAppearance = bot
    ? botAppearance(bot.name, meta)
    : {
        shape: 'circle',
        color: null
      }

  const [shape, setShape] = useState(appearance.shape)
  const [color, setColor] = useState<null | string>(appearance.color)
  const [image, setImage] = useState<null | string>(appearance.image ?? null)
  const [imagePicked, setImagePicked] = useState(false)
  // A thin row from another connection carries its backend's title on the
  // row itself; there may be no local record for it.
  const openingTitle = bot ? heldOrRowTitle(bot, meta) : ''

  const opening: EditProfileLook = {
    shape: appearance.shape,
    color: appearance.color,
    image: appearance.image ?? null,
    title: openingTitle
  }

  const [opened, setOpened] = useState(opening)
  const [title, setTitle] = useState(openingTitle)
  const [description, setDescription] = useState(bot?.description || '')
  const [busy, setBusy] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const [adv, setAdv] = useState(emptyAdvancedState())
  // SOUL.md's newer text, while the user still has to choose between it and their own.
  const [diskSoul, setDiskSoul] = useState<null | string>(null)

  // Re-seed local state each time a different bot opens the dialog.
  const [seedKey, setSeedKey] = useState<null | string>(null)
  const currentKey = bot ? `${botSelectionKey(bot)}:${open}` : null

  if (currentKey !== seedKey) {
    setSeedKey(currentKey)

    if (bot && open) {
      setShape(appearance.shape)
      setColor(appearance.color)
      setImage(appearance.image ?? null)
      setImagePicked(false)
      setTitle(openingTitle)
      setOpened(opening)
      setDescription(bot.description || '')
      setBusy(false)
      setAdvanced(false)
      setAdv(emptyAdvancedState())
      setDiskSoul(null)
    }
  }

  if (!bot) {
    return null
  }

  // The dialog closes whatever the outcome, so a message about a part that was not saved stays (durationMs: 0).
  const submit = async () => {
    if (busy) {
      return
    }

    setBusy(true)
    setDiskSoul(null)
    let advancedFailed = false

    const look = editedLook(opened, { shape, color, image, title }, imagePicked)
    const persistence = look ? await saveBotMeta(bot, look) : null

    // Only an explicit remote failure is an error — 'unsupported' is the
    // documented older-gateway fallback (local wins, silently), and toasting
    // it would flag every save on every legacy setup forever.
    const lookFailed = persistence?.serverOutcome === 'failed'

    if (lookFailed) {
      host.notify({
        kind: 'error',
        durationMs: 0,
        message: b.avatar.savedLocally
      })
    }

    if (persistence?.serverOutcome === 'persisted') {
      queryClient.invalidateQueries({
        queryKey: ROSTER_KEY
      })
    }

    const desc = description.trim()

    if (desc !== (bot.description || '').trim()) {
      try {
        await requestForBot(bot, 'cli.exec', {
          // Older gateways read an empty --text as "show it"; they trim a blank one to a cleared description.
          argv: ['profile', 'describe', bot.name, '--text', desc || ' ']
        })
        queryClient.invalidateQueries({
          queryKey: ROSTER_KEY
        })
      } catch (err) {
        host.notifyError(err, b.avatar.savedLocallyDescriptionFailed, { durationMs: 0 })
      }
    }

    if (adv.loaded && (adv.dirtyModel || adv.dirtySoul || adv.dirtySkills || adv.dirtyToolsets || adv.dirtyMcp)) {
      try {
        const res = await applyAdvancedConfig(bot, adv)
        const failed = Object.entries(res?.applied || {}).filter(([, ok]) => !ok)

        if (failed.length) {
          advancedFailed = true
          host.notify({
            kind: 'error',
            durationMs: 0,
            message: b.editor.sectionsFailed(failed.map(([k]) => k).join(', '))
          })
        }
      } catch (err) {
        advancedFailed = true
        host.notifyError(err, b.bot.advancedFailed, { durationMs: 0 })
      }
    }

    if (!advancedFailed && !lookFailed) {
      host.notify({
        kind: 'success',
        message: b.editor.updated(displayName(bot, { title }))
      })
    }

    setBusy(false)
    onClose()
  }

  // Nothing is saved while SOUL.md holds newer text than the one edited here: the notice asks first.
  const save = async () => {
    if (busy) {
      return
    }

    setBusy(true)

    try {
      const newer = await newerSoul(bot, adv)

      if (newer === null) {
        await submit()

        return
      }

      setDiskSoul(newer)
      setAdvanced(true)
    } catch (err) {
      host.notifyError(err, b.bot.advancedFailed)
    }

    setBusy(false)
  }

  return (
    <Dialog onOpenChange={value => !value && !busy && onClose()} open={open}>
      <DialogContent className={AGENT_DIALOG_CLASS}>
        <DialogHeader>
          <DialogTitle>{b.bot.editTitle}</DialogTitle>
          <DialogDescription>{b.editor.editDescription(displayName(bot, null), bot.name)}</DialogDescription>
        </DialogHeader>
        <div className="grid gap-4">
          <div className="flex justify-center py-1">
            <AvatarEditorPreview color={color} image={image} name={bot.name} shape={shape} size={64} />
          </div>
          <AvatarPicker
            color={color}
            generateSeed={{
              name: bot.name,
              title,
              description
            }}
            image={image}
            onColor={setColor}
            onImage={next => {
              setImage(next)
              setImagePicked(true)
            }}
            onShape={setShape}
            shape={shape}
          />
          {labeled(
            b.editor.title,
            <Input
              onChange={event => setTitle(event.target.value)}
              placeholder={displayName(bot, null)}
              value={title}
            />
          )}
          {labeled(
            b.editor.description,
            <Textarea
              className="min-h-16"
              onChange={event => setDescription(event.target.value)}
              placeholder={b.bot.helpPromptPlaceholder}
              value={description}
            />
          )}
          <Button
            className="flex items-center gap-1 text-xs font-medium text-(--ui-text-tertiary) hover:text-(--ui-text-secondary)"
            onClick={() => setAdvanced(v => !v)}
            size="inline"
            variant="text"
          >
            <DisclosureCaret open={advanced} />
            {b.bot.advancedHint}
          </Button>
          {advanced ? (
            <div
              className="rounded-[var(--portal-radius-card,0.375rem)] border border-(--ui-stroke-secondary) p-[var(--portal-settings-card-pad,0.75rem)]"
              data-slot="advanced-profile-frame"
            >
              <AdvancedProfileConfig bot={bot} setState={setAdv} state={adv} />
            </div>
          ) : null}
          {diskSoul !== null && (
            <div ref={revealNotice}>
              <DiskChangedNotice
                className="rounded"
                onDiscard={() => {
                  setAdv(prev => ({ ...prev, dirtySoul: false, loadedSoul: diskSoul, soul: diskSoul }))
                  setDiskSoul(null)
                }}
                onOverwrite={() => void submit()}
              />
            </div>
          )}
        </div>
        <DialogFooter
          className="border-t border-(--portal-stroke-divider,var(--ui-stroke-secondary)) pt-4"
          data-divider="true"
        >
          <Button disabled={busy} onClick={onClose} variant="ghost">
            {t.common.cancel}
          </Button>
          <Button disabled={busy} onClick={() => void save()}>
            {busy ? t.common.saving : t.common.save}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

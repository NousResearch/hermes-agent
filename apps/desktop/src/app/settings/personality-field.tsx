import { type FormEvent, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { confirm } from '@/store/confirm'
import type { HermesConfigRecord } from '@/types/hermes'

import { useHostSupport } from '../hooks/use-host-support'

import { ConfigField, type ConfigFieldProps } from './config-field'
import { setConfigField } from './helpers'
import {
  type CustomPersonality,
  draftFromPersonality,
  findCustomPersonality,
  type PersonalityDraft,
  type PersonalityDraftErrors,
  validatePersonalityDraft,
  withoutPersonality,
  withPersonality
} from './personalities'
import { ResponseStyleField } from './response-style-field'

// The picker entry that opens the create dialog; never saved as a value.
const CUSTOM_OPTION = '__custom_personality__'

interface PersonalityFieldProps extends Omit<ConfigFieldProps, 'onChange'> {
  config: HermesConfigRecord
  /** The agent whose backend saves the edit: it decides whether Delete can work. */
  profile?: ProfileScope
  /** Applies an edit to the page draft; *removed* names the entries a Delete dropped. */
  onConfigChange: (next: HermesConfigRecord, removed?: readonly string[][]) => void
  /** The profile the page's "Applies to" names, shown as the Response style scope. */
  profileName?: null | string
}

/** `display.personality`: the picker plus a "Custom…" entry, and Edit/Delete for the selected
 *  user-defined personality. Every write goes through the page draft, so it lands on the profile
 *  the page's "Applies to" names. */
export function PersonalityField({ config, onConfigChange, profile, profileName, ...props }: PersonalityFieldProps) {
  const { t } = useI18n()
  const p = t.settings.personalities
  const [dialog, setDialog] = useState<null | { editing?: CustomPersonality }>(null)
  const support = useHostSupport(profile)
  const selected = findCustomPersonality(config, props.value)

  // A backend that cannot unset (an older one, or a package-managed config it never writes) keeps
  // the entry, so the Delete would only look done: offer it only where every block holding the
  // name is removable.
  const deletable =
    selected !== undefined &&
    withoutPersonality(config, selected.name).unset.every(path =>
      support.configUnset.includes(path.slice(0, -1).join('.'))
    )

  const remove = async (entry: CustomPersonality) => {
    const ok = await confirm({
      confirmLabel: p.delete,
      description: p.deleteDescription,
      destructive: true,
      title: p.deleteTitle(entry.name)
    })

    if (ok) {
      const { config: next, unset } = withoutPersonality(config, entry.name)
      onConfigChange(next, unset)
    }
  }

  return (
    <>
      <ConfigField
        {...props}
        descriptionExtra={
          selected ? (
            <span className="inline-flex items-center gap-3" data-slot="personality-actions">
              <Button onClick={() => setDialog({ editing: selected })} size="inline" variant="textStrong">
                {p.edit}
              </Button>
              <Button disabled={!deletable} onClick={() => void remove(selected)} size="inline" variant="textStrong">
                {p.delete}
              </Button>
              {!deletable && !support.pending && (
                <span data-slot="personality-delete-reason">{p.deleteUnsupported}</span>
              )}
            </span>
          ) : undefined
        }
        enumOptions={[...(props.enumOptions ?? []), CUSTOM_OPTION]}
        onChange={value => {
          if (value === CUSTOM_OPTION) {
            setDialog({})
          } else {
            onConfigChange(setConfigField(config, props.schemaKey, value))
          }
        }}
        optionLabels={{ ...props.optionLabels, [CUSTOM_OPTION]: p.custom }}
      />
      <ResponseStyleField
        config={config}
        onConfigChange={onConfigChange}
        profile={profile}
        profileName={profileName}
      />
      {dialog && (
        <PersonalityDialog
          config={config}
          editing={dialog.editing}
          onClose={() => setDialog(null)}
          onSave={draft => {
            onConfigChange(withPersonality(config, draft, dialog.editing))
            setDialog(null)
          }}
        />
      )}
    </>
  )
}

interface PersonalityDialogProps {
  config: HermesConfigRecord
  editing?: CustomPersonality
  onClose: () => void
  onSave: (draft: PersonalityDraft) => void
}

function PersonalityDialog({ config, editing, onClose, onSave }: PersonalityDialogProps) {
  const { t } = useI18n()
  const p = t.settings.personalities
  const [draft, setDraft] = useState(() => draftFromPersonality(editing))
  const [submitted, setSubmitted] = useState(false)
  const errors = validatePersonalityDraft(config, draft, editing)
  const shown: PersonalityDraftErrors = submitted ? errors : {}
  const nameError = shown.name
  const promptError = shown.systemPrompt
  const set = (field: keyof PersonalityDraft, value: string) => setDraft(current => ({ ...current, [field]: value }))

  const submit = (event: FormEvent) => {
    event.preventDefault()
    setSubmitted(true)

    if (!errors.name && !errors.systemPrompt) {
      onSave(draft)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && onClose()} open>
      <DialogContent className="max-w-lg" data-slot="personality-dialog">
        <DialogHeader>
          <DialogTitle>{editing ? p.editTitle(editing.name) : p.createTitle}</DialogTitle>
          <DialogDescription>{p.dialogDescription}</DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" noValidate onSubmit={submit}>
          <Field htmlFor="personality-name" label={p.name}>
            <Input
              aria-invalid={Boolean(nameError)}
              autoFocus={!editing}
              className="font-mono sm:max-w-56"
              disabled={Boolean(editing)}
              id="personality-name"
              onChange={event => set('name', event.target.value)}
              placeholder={p.namePlaceholder}
              value={draft.name}
            />
            <FieldHint error={Boolean(nameError)}>{nameError ? p.errors[nameError] : p.nameHint}</FieldHint>
          </Field>
          <Field htmlFor="personality-description" label={p.description} optional optionalLabel={p.optional}>
            <Input
              id="personality-description"
              onChange={event => set('description', event.target.value)}
              placeholder={p.descriptionPlaceholder}
              value={draft.description}
            />
          </Field>
          <Field htmlFor="personality-prompt" label={p.systemPrompt}>
            <Textarea
              aria-invalid={Boolean(promptError)}
              autoFocus={Boolean(editing)}
              className="min-h-32 resize-y"
              id="personality-prompt"
              onChange={event => set('systemPrompt', event.target.value)}
              placeholder={p.systemPromptPlaceholder}
              value={draft.systemPrompt}
            />
            {promptError && <FieldHint error>{p.errors[promptError]}</FieldHint>}
          </Field>

          <DialogFooter>
            <Button onClick={onClose} type="button" variant="outline">
              {p.cancel}
            </Button>
            <Button type="submit">{editing ? p.save : p.create}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

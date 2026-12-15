/**
 * Office templates — a format-first gallery behind the composer's "+" menu.
 *
 * Built only from existing seams: a `composer.attachments` row opens the
 * gallery, the cards come from this plugin's read-only REST router
 * (`plugins/office-templates/dashboard/plugin_api.py`, via `ctx.rest`), and a
 * pick goes through the composer's own `insertText`, which adds to the draft
 * the user already has. Cancel, closing and switching between cards write
 * nothing, start no job and send nothing.
 */

import {
  atom,
  Button,
  cn,
  COMPOSER_AREAS,
  type ComposerAttachmentProvider,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  type HermesPlugin,
  type PluginRestOptions,
  useQuery,
  useValue
} from '@hermes/plugin-sdk'
import { useEffect, useId, useState } from 'react'

import {
  buildTemplateDraft,
  canInsertTemplate,
  OFFICE_FORMATS,
  type OfficeFormat,
  type OfficeTemplateCard,
  type OfficeTemplatesResponse,
  templatesForFormat
} from './gallery-model'
import { OFFICE_TEMPLATE_LOCALES, PLUGIN_ID, useGalleryCopy } from './i18n'

type Rest = <T>(path: string, opts?: PluginRestOptions) => Promise<T>

/** The open gallery: the composer that asked for it (its `insertText`) and a fresh key per opening,
 *  so nothing chosen in an earlier opening survives into the next. */
interface GalleryRequest {
  insert: (text: string) => void
  key: number
}

const $request = atom<GalleryRequest | null>(null)
/** Mounted composer hosts; only the first renders the (portaled) dialog. */
const $hosts = atom<string[]>([])
let rest: null | Rest = null
let openings = 0

function TemplateThumb({ card }: { card: OfficeTemplateCard }) {
  const copy = useGalleryCopy()

  const preview = useQuery({
    enabled: card.has_preview && rest !== null,
    queryFn: () => rest!<{ data_url: string }>(`/templates/${encodeURIComponent(card.slug)}/preview`),
    queryKey: [PLUGIN_ID, 'preview', card.slug],
    retry: false,
    staleTime: 60_000
  })

  const src = preview.data?.data_url

  return src?.startsWith('data:image/png;base64,') ? (
    <img alt="" className="h-24 w-full rounded-md object-cover" src={src} />
  ) : (
    <div className="grid h-24 w-full place-items-center rounded-md bg-(--ui-bg-tertiary) text-xs text-muted-foreground">
      {copy.noPreview}
    </div>
  )
}

function TemplateTile({
  card,
  onSelect,
  selected
}: {
  card: OfficeTemplateCard
  onSelect: () => void
  selected: boolean
}) {
  const copy = useGalleryCopy()

  return (
    <button
      aria-pressed={selected}
      className={cn(
        'flex flex-col gap-1.5 rounded-lg border p-2 text-left text-xs transition-colors',
        selected ? 'border-primary bg-(--ui-bg-tertiary)' : 'border-border hover:bg-(--ui-bg-tertiary)'
      )}
      data-template-slug={card.slug}
      onClick={onSelect}
      type="button"
    >
      <TemplateThumb card={card} />
      <span className="truncate text-sm font-medium text-foreground">{card.title}</span>
      <span className="text-muted-foreground">
        {copy.output}: {copy.outputs[card.format]}
      </span>
      <span className="text-muted-foreground">
        {copy.inputs}: {card.fields.length ? card.fields.join(', ') : copy.noInputs}
      </span>
      {card.unavailable.includes('template_missing') && (
        <span className="text-destructive">{copy.templateMissing}</span>
      )}
      {card.unavailable.includes('helper_missing') && (
        <span className="text-amber-600 dark:text-amber-400">{copy.helperMissing}</span>
      )}
    </button>
  )
}

function GalleryDialog({ request }: { request: GalleryRequest }) {
  const copy = useGalleryCopy()
  const [format, setFormat] = useState<OfficeFormat>('docx')
  const [selected, setSelected] = useState<null | string>(null)

  const templates = useQuery({
    enabled: rest !== null,
    queryFn: () => rest!<OfficeTemplatesResponse>('/templates'),
    queryKey: [PLUGIN_ID, 'templates', request.key],
    retry: false
  })

  const cards = templatesForFormat(templates.data?.templates ?? [], format)
  const chosen = cards.find(card => card.slug === selected) ?? null
  const close = () => $request.set(null)

  const insert = () => {
    if (!chosen || !canInsertTemplate(chosen)) {
      return
    }

    close()
    request.insert(buildTemplateDraft(chosen, copy.draft))
  }

  return (
    <Dialog onOpenChange={open => !open && close()} open>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>{copy.title}</DialogTitle>
          <DialogDescription>{copy.description}</DialogDescription>
        </DialogHeader>
        <div className="flex gap-1" role="tablist">
          {OFFICE_FORMATS.map(f => (
            <Button
              aria-selected={f === format}
              key={f}
              onClick={() => {
                setFormat(f)
                setSelected(null)
              }}
              role="tab"
              size="sm"
              variant={f === format ? 'secondary' : 'ghost'}
            >
              {copy.format[f]}
            </Button>
          ))}
        </div>
        <div className="max-h-96 min-h-32 overflow-y-auto">
          {templates.isPending ? (
            <p className="text-sm text-muted-foreground">{copy.loading}</p>
          ) : templates.isError ? (
            <p className="text-sm text-destructive">{copy.loadFailed}</p>
          ) : cards.length === 0 ? (
            <p className="text-sm text-muted-foreground">{copy.empty}</p>
          ) : (
            <div className="grid grid-cols-3 gap-2">
              {cards.map(card => (
                <TemplateTile
                  card={card}
                  key={card.slug}
                  onSelect={() => setSelected(card.slug)}
                  selected={card.slug === selected}
                />
              ))}
            </div>
          )}
        </div>
        <DialogFooter>
          <Button onClick={close} variant="ghost">
            {copy.cancel}
          </Button>
          <Button disabled={!chosen || !canInsertTemplate(chosen)} onClick={insert}>
            {copy.insert}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

/** Rendered by every composer; only the first mounted one hosts the dialog, which portals anyway. */
function GalleryHost() {
  const id = useId()
  const hosts = useValue($hosts)
  const request = useValue($request)

  useEffect(() => {
    $hosts.set([...$hosts.get(), id])

    return () => $hosts.set($hosts.get().filter(host => host !== id))
  }, [id])

  return hosts[0] === id && request ? <GalleryDialog key={request.key} request={request} /> : null
}

export function openTemplateGallery(insert: (text: string) => void): void {
  openings += 1
  $request.set({ insert, key: openings })
}

const plugin: HermesPlugin = {
  id: PLUGIN_ID,
  name: 'Office templates',
  description: "Start a Word, Excel or PowerPoint request from this profile's approved templates.",
  // Opt-in (Capabilities ▸ Plugins), like kanban: a profile with no `office-templates/` folder
  // never gets a "+" row that can only open an empty gallery.
  defaultEnabled: false,
  register(ctx) {
    ctx.i18n.register(OFFICE_TEMPLATE_LOCALES)
    rest = ctx.rest
    ctx.onDispose(() => {
      rest = null
      $request.set(null)
    })
    ctx.register({ id: 'gallery-host', area: COMPOSER_AREAS.top, render: () => <GalleryHost /> })

    // The row label is static data, so it is re-registered in the new language on a locale switch.
    const registerRow = () =>
      ctx.register({
        id: 'gallery-row',
        area: COMPOSER_AREAS.attachments,
        data: {
          icon: 'file-media',
          label: ctx.i18n.t('menuLabel'),
          run: ({ insertText }) => openTemplateGallery(insertText)
        } satisfies ComposerAttachmentProvider
      })

    let disposeRow = registerRow()
    ctx.i18n.onLocaleChange(() => {
      disposeRow()
      disposeRow = registerRow()
    })
  }
}

export default plugin

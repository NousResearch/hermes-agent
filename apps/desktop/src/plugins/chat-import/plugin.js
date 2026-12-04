import {
  Button,
  Checkbox,
  GlyphSpinner,
  host,
  ListRow,
  SegmentedControl,
  usePluginI18n,
  useSettingsOwner
} from '@hermes/plugin-sdk'
import { useEffect, useMemo, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

export const ID = 'chat-import'
export const JOB_POLL_MS = 1000
export const CONVEX_TEMPLATE = 'convex'
export const SIGNED_OUT = 'unitalk_signed_out'
const PREVIEW_TIMEOUT_MS = 5 * 60 * 1000
const FINISHED = new Set(['completed', 'cancelled', 'failed'])
const MAX_LISTED_FAILURES = 5

export const LOCALES = {
  en: {
    title: 'Chat import',
    intro:
      'Bring your conversations from other assistants into Hermes. Each one becomes a session you can search and continue.',
    source: 'Source',
    sourceFile: 'Export file',
    sourceUnitalk: 'Unitalk',
    fileTitle: 'Export file',
    fileDescription: 'The ZIP export from ChatGPT, Claude or Grok.',
    chooseFile: 'Choose file',
    unitalkTitle: 'Unitalk chats',
    unitalkDescription: 'Chats from your Unitalk account, in the active organization.',
    loadChats: 'Load chats',
    reading: 'Reading conversations…',
    found: (provider, count) => `${provider}: ${count === 1 ? '1 conversation' : `${count} conversations`}`,
    nothingFound: 'No conversations to import were found.',
    selectAll: 'Select all',
    messages: count => (count === 1 ? '1 message' : `${count} messages`),
    importSelected: count => (count === 1 ? 'Import 1 conversation' : `Import ${count} conversations`),
    chooseAnother: 'Start over',
    importing: (done, total) => `Importing ${done} of ${total}…`,
    cancel: 'Cancel',
    cancelling: 'Stopping after the current conversation…',
    completed: 'Import finished',
    cancelled: 'Import cancelled',
    failed: 'Import failed',
    imported: count => (count === 1 ? '1 conversation imported' : `${count} conversations imported`),
    skipped: count => (count === 1 ? '1 already imported, skipped' : `${count} already imported, skipped`),
    failedCount: count => (count === 1 ? '1 conversation failed' : `${count} conversations failed`),
    moreFailures: count => `and ${count} more`,
    importMore: 'Import more',
    dataFileRequired: filename =>
      `This is the manifest of a Claude export. Download ${filename} from Claude and choose that ZIP instead.`,
    openExport: 'Open the Claude download',
    signedOut: 'Sign in to Unitalk to import your chats.',
    signIn: 'Sign in',
    failedAt: step => `failed at ${step}`,
    errorRef: id => `ref ${id}`,
    steps: {
      upload_read: 'reading the file',
      manifest_read: 'reading the manifest',
      archive_read: 'reading the archive',
      upload_lookup: 'finding the upload',
      job_lookup: 'finding the import',
      session_db: 'opening the session database',
      session_import: 'saving sessions',
      unitalk_session: 'Unitalk sign-in',
      convex_request: 'reading Unitalk chats'
    }
  },
  fr: {
    title: 'Import de conversations',
    intro:
      'Importez vos conversations d’autres assistants dans Hermes. Chacune devient une session que vous pouvez rechercher et poursuivre.',
    source: 'Source',
    sourceFile: 'Fichier d’export',
    sourceUnitalk: 'Unitalk',
    fileTitle: 'Fichier d’export',
    fileDescription: 'L’export ZIP de ChatGPT, Claude ou Grok.',
    chooseFile: 'Choisir un fichier',
    unitalkTitle: 'Conversations Unitalk',
    unitalkDescription: 'Les conversations de votre compte Unitalk, dans l’organisation active.',
    loadChats: 'Charger les conversations',
    reading: 'Lecture des conversations…',
    found: (provider, count) => `${provider} : ${count === 1 ? '1 conversation' : `${count} conversations`}`,
    nothingFound: 'Aucune conversation à importer.',
    selectAll: 'Tout sélectionner',
    messages: count => (count === 1 ? '1 message' : `${count} messages`),
    importSelected: count => (count === 1 ? 'Importer 1 conversation' : `Importer ${count} conversations`),
    chooseAnother: 'Recommencer',
    importing: (done, total) => `Import de ${done} sur ${total}…`,
    cancel: 'Annuler',
    cancelling: 'Arrêt après la conversation en cours…',
    completed: 'Import terminé',
    cancelled: 'Import annulé',
    failed: 'Échec de l’import',
    imported: count => (count === 1 ? '1 conversation importée' : `${count} conversations importées`),
    skipped: count => (count === 1 ? '1 déjà importée, ignorée' : `${count} déjà importées, ignorées`),
    failedCount: count => (count === 1 ? '1 conversation en échec' : `${count} conversations en échec`),
    moreFailures: count => `et ${count} de plus`,
    importMore: 'Importer d’autres conversations',
    dataFileRequired: filename =>
      `Ceci est le manifeste d’un export Claude. Téléchargez ${filename} depuis Claude et choisissez ce ZIP.`,
    openExport: 'Ouvrir le téléchargement Claude',
    signedOut: 'Connectez-vous à Unitalk pour importer vos conversations.',
    signIn: 'Se connecter',
    failedAt: step => `échec à l’étape ${step}`,
    errorRef: id => `réf. ${id}`,
    steps: {
      upload_read: 'lecture du fichier',
      manifest_read: 'lecture du manifeste',
      archive_read: 'lecture de l’archive',
      upload_lookup: 'recherche de l’envoi',
      job_lookup: 'recherche de l’import',
      session_db: 'ouverture de la base des sessions',
      session_import: 'enregistrement des sessions',
      unitalk_session: 'connexion Unitalk',
      convex_request: 'lecture des conversations Unitalk'
    }
  }
}

function jsonBody(error) {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const start = message.indexOf('{')
  if (start < 0) return null
  try {
    const body = JSON.parse(message.slice(start))
    return body && typeof body === 'object' ? body : null
  } catch {
    return null
  }
}

const textField = (body, key) => (typeof body?.[key] === 'string' && body[key] ? body[key] : null)

export function describeFailure(error) {
  const body = jsonBody(error)
  const detail = body?.detail
  const raw = error instanceof Error ? error.message : String(error ?? '')
  return {
    dataFile: detail?.error === 'data_file_required' ? detail : null,
    message:
      textField(body, 'detail') ??
      (raw.replace(/^Error invoking remote method '[^']+': /, '').replace(/^Error: /, '') || 'Something went wrong.'),
    requestId: textField(body, 'requestId'),
    signedOut: raw === SIGNED_OUT || textField(body, 'step') === 'unitalk_session',
    step: textField(body, 'step')
  }
}

export function createImportApi(rest, getConvexToken, scope) {
  const job = id => `/jobs/${encodeURIComponent(id)}`
  const call = (path, options) => (scope ? rest(path, { ...options, scope }) : options ? rest(path, options) : rest(path))

  return {
    previewFile: async file =>
      call('/preview', {
        method: 'POST',
        timeoutMs: PREVIEW_TIMEOUT_MS,
        upload: { bytes: await file.arrayBuffer(), contentType: file.type || undefined, filename: file.name }
      }),
    previewUnitalk: async () => {
      const token = await getConvexToken()
      if (!token) throw new Error(SIGNED_OUT)
      return call('/unitalk/preview', { body: { token }, method: 'POST', timeoutMs: PREVIEW_TIMEOUT_MS })
    },
    startImport: (uploadId, ids) => call('/import', { body: { ids, uploadId }, method: 'POST' }),
    job: id => call(job(id)),
    cancel: id => call(`${job(id)}/cancel`, { method: 'POST' })
  }
}

export function convexTokenGetter(clerk) {
  return async () => (typeof clerk?.getToken === 'function' ? clerk.getToken({ template: CONVEX_TEMPLATE }) : null)
}

function stepLabel(t, step) {
  const text = t(`steps.${step}`)
  return text && text !== `steps.${step}` ? text : step
}

function FailureNote({ failure, openExternal, signIn }) {
  const t = usePluginI18n(ID)
  if (failure.dataFile) {
    return jsxs('div', {
      className: 'grid gap-2 text-sm',
      role: 'alert',
      children: [
        jsx('p', { children: t('dataFileRequired', failure.dataFile.filename) }),
        failure.dataFile.exportUrl
          ? jsx(Button, {
              className: 'justify-self-start',
              onClick: () => openExternal(failure.dataFile.exportUrl),
              size: 'sm',
              variant: 'outline',
              children: t('openExport')
            })
          : null
      ]
    })
  }
  const where = [
    failure.step ? t('failedAt', stepLabel(t, failure.step)) : null,
    failure.requestId ? t('errorRef', failure.requestId) : null
  ]
    .filter(Boolean)
    .join(', ')
  return jsxs('div', {
    className: 'grid gap-2 text-sm text-(--ui-text-secondary)',
    role: 'alert',
    children: [
      jsx('p', {
        children: failure.signedOut ? t('signedOut') : where ? `${failure.message} (${where})` : failure.message
      }),
      failure.signedOut && signIn
        ? jsx(Button, { className: 'justify-self-start', onClick: signIn, size: 'sm', children: t('signIn') })
        : null
    ]
  })
}

function SourcePicker({ source, onSource, onFile, onUnitalk }) {
  const t = usePluginI18n(ID)
  const input = useRef(null)
  const fileSource = source === 'file'

  return jsxs('div', {
    className: 'grid',
    children: [
      jsx(ListRow, {
        action: jsx(SegmentedControl, {
          onChange: onSource,
          options: [
            { id: 'file', label: t('sourceFile') },
            { id: 'unitalk', label: t('sourceUnitalk') }
          ],
          value: source
        }),
        title: t('source')
      }),
      jsx(ListRow, {
        action: jsx(Button, {
          onClick: () => (fileSource ? input.current?.click() : onUnitalk()),
          children: fileSource ? t('chooseFile') : t('loadChats')
        }),
        description: fileSource ? t('fileDescription') : t('unitalkDescription'),
        title: fileSource ? t('fileTitle') : t('unitalkTitle')
      }),
      jsx('input', {
        accept: '.zip,.json,application/zip,application/json',
        'aria-label': t('chooseFile'),
        className: 'hidden',
        onChange: event => {
          const file = event.target.files?.[0]
          event.target.value = ''
          if (file) onFile(file)
        },
        ref: input,
        type: 'file'
      })
    ]
  })
}

function ConversationPicker({ preview, selected, onSelected, onImport, onReset }) {
  const t = usePluginI18n(ID)
  const all = preview.conversations.map(c => c.id)
  const allSelected = all.length > 0 && all.every(id => selected.has(id))
  const toggle = (id, on) => {
    const next = new Set(selected)
    if (on) next.add(id)
    else next.delete(id)
    onSelected(next)
  }

  return jsxs('div', {
    className: 'grid gap-3',
    children: [
      jsx('h3', { className: 'text-sm font-medium', children: t('found', preview.providerName, all.length) }),
      all.length === 0
        ? jsx('p', { className: 'text-sm text-(--ui-text-tertiary)', children: t('nothingFound') })
        : jsxs('label', {
            className: 'flex items-center gap-2 text-sm',
            children: [
              jsx(Checkbox, {
                checked: allSelected,
                onCheckedChange: on => onSelected(on === true ? new Set(all) : new Set())
              }),
              t('selectAll')
            ]
          }),
      jsx('ul', {
        className: 'grid max-h-80 gap-1 overflow-y-auto rounded-md border border-(--ui-stroke-secondary) p-2',
        hidden: all.length === 0,
        children: preview.conversations.map(conversation =>
          jsx(
            'li',
            {
              children: jsxs('label', {
                className: 'flex items-center gap-2 text-sm',
                children: [
                  jsx(Checkbox, {
                    checked: selected.has(conversation.id),
                    onCheckedChange: on => toggle(conversation.id, on === true)
                  }),
                  jsx('span', { className: 'min-w-0 flex-1 truncate', children: conversation.title }),
                  jsx('span', {
                    className: 'text-xs text-(--ui-text-tertiary)',
                    children: t('messages', conversation.messages)
                  })
                ]
              })
            },
            conversation.id
          )
        )
      }),
      jsxs('div', {
        className: 'flex gap-2',
        children: [
          jsx(Button, {
            disabled: selected.size === 0,
            onClick: onImport,
            children: t('importSelected', selected.size)
          }),
          jsx(Button, { onClick: onReset, variant: 'ghost', children: t('chooseAnother') })
        ]
      })
    ]
  })
}

function JobSummary({ job, titles }) {
  const t = usePluginI18n(ID)
  const failures = Object.entries(job.failed ?? {})

  return jsxs('div', {
    className: 'grid gap-1 text-sm',
    children: [
      jsx('h3', { className: 'font-medium', children: t(job.status) }),
      job.status === 'failed'
        ? jsx(FailureNote, { failure: { message: job.error ?? '', requestId: job.requestId, step: job.step } })
        : null,
      job.imported?.length ? jsx('p', { children: t('imported', job.imported.length) }) : null,
      job.skipped?.length ? jsx('p', { children: t('skipped', job.skipped.length) }) : null,
      failures.length ? jsx('p', { children: t('failedCount', failures.length) }) : null,
      jsx('ul', {
        className: 'grid gap-0.5 text-xs text-(--ui-text-tertiary)',
        children: [
          ...failures
            .slice(0, MAX_LISTED_FAILURES)
            .map(([id, error]) => jsx('li', { children: `${titles.get(id) ?? id}: ${error}` }, id)),
          failures.length > MAX_LISTED_FAILURES
            ? jsx('li', { children: t('moreFailures', failures.length - MAX_LISTED_FAILURES) }, 'more')
            : null
        ]
      })
    ]
  })
}

function JobProgress({ job, onCancel, cancelling }) {
  const t = usePluginI18n(ID)
  const done = job.completedIds?.length ?? 0
  const percent = job.total ? Math.round((done / job.total) * 100) : 0

  return jsxs('div', {
    className: 'grid gap-2 text-sm',
    children: [
      jsx('p', { children: cancelling ? t('cancelling') : t('importing', done, job.total) }),
      jsx('div', {
        'aria-valuemax': job.total,
        'aria-valuenow': done,
        className: 'h-1.5 overflow-hidden rounded-full bg-(--ui-stroke-secondary)',
        role: 'progressbar',
        children: jsx('div', {
          className: 'h-full bg-(--ui-accent) transition-[width]',
          style: { width: `${percent}%` }
        })
      }),
      jsx(Button, {
        className: 'justify-self-start',
        disabled: cancelling,
        onClick: onCancel,
        size: 'sm',
        variant: 'outline',
        children: t('cancel')
      })
    ]
  })
}

function useJobPolling(api, job, setJob, pollMs) {
  const jobId = job?.id
  const running = Boolean(job) && !FINISHED.has(job.status)

  useEffect(() => {
    if (!running) return undefined
    let stopped = false
    const timer = setInterval(async () => {
      const next = await api.job(jobId).catch(() => null)
      if (!stopped && next) setJob(next)
    }, pollMs)
    return () => {
      stopped = true
      clearInterval(timer)
    }
  }, [api, jobId, pollMs, running, setJob])
}

export function ChatImportPage({ api, openExternal, signIn, pollMs = JOB_POLL_MS }) {
  const t = usePluginI18n(ID)
  const [source, setSource] = useState('file')
  const [busy, setBusy] = useState(false)
  const [failure, setFailure] = useState(null)
  const [preview, setPreview] = useState(null)
  const [selected, setSelected] = useState(new Set())
  const [job, setJob] = useState(null)
  const [cancelling, setCancelling] = useState(false)

  useJobPolling(api, job, setJob, pollMs)

  const reset = () => {
    setFailure(null)
    setPreview(null)
    setSelected(new Set())
    setJob(null)
    setCancelling(false)
  }

  const load = async read => {
    reset()
    setBusy(true)
    try {
      const result = await read()
      setPreview(result)
      setSelected(new Set(result.conversations.map(c => c.id)))
    } catch (error) {
      setFailure(describeFailure(error))
    } finally {
      setBusy(false)
    }
  }

  const start = async () => {
    setFailure(null)
    const ids = preview.conversations.map(c => c.id).filter(id => selected.has(id))
    try {
      const { jobId } = await api.startImport(preview.uploadId, ids)
      setJob({ completedIds: [], id: jobId, status: 'importing', total: ids.length })
    } catch (error) {
      setFailure(describeFailure(error))
    }
  }

  const cancel = async () => {
    setCancelling(true)
    await api.cancel(job.id).catch(error => setFailure(describeFailure(error)))
  }

  const finished = job && FINISHED.has(job.status)
  const titles = new Map((preview?.conversations ?? []).map(c => [c.id, c.title]))

  return jsxs('section', {
    'aria-label': t('title'),
    className: 'grid max-w-3xl gap-4',
    children: [
      jsx('p', { className: 'text-sm text-(--ui-text-secondary)', children: t('intro') }),
      !preview && !busy
        ? jsx(SourcePicker, {
            onFile: file => load(() => api.previewFile(file)),
            onSource: value => {
              reset()
              setSource(value)
            },
            onUnitalk: () => load(() => api.previewUnitalk()),
            source
          })
        : null,
      busy
        ? jsxs('p', { className: 'flex items-center gap-2 text-sm', children: [jsx(GlyphSpinner, {}), t('reading')] })
        : null,
      failure ? jsx(FailureNote, { failure, openExternal, signIn }) : null,
      preview && !job
        ? jsx(ConversationPicker, { onImport: start, onReset: reset, onSelected: setSelected, preview, selected })
        : null,
      job && !finished ? jsx(JobProgress, { cancelling, job, onCancel: cancel }) : null,
      finished ? jsx(JobSummary, { job, titles }) : null,
      finished ? jsx(Button, { className: 'justify-self-start', onClick: reset, children: t('importMore') }) : null
    ]
  })
}

export function AgentChatImportPage({ getConvexToken, rest, ...props }) {
  const owner = useSettingsOwner()
  const connectionId = owner?.connectionId
  const profile = owner?.profile

  const api = useMemo(
    () => createImportApi(rest, getConvexToken, profile ? { connectionId, profile } : undefined),
    [connectionId, getConvexToken, profile, rest]
  )

  return jsx(ChatImportPage, { api, ...props })
}

export default {
  id: ID,
  name: 'Chat Import',
  description: 'Import conversations from ChatGPT, Claude, Grok and Unitalk into Hermes sessions.',
  register(ctx) {
    ctx.i18n.register(LOCALES)

    const clerk = host.clerk
    const getConvexToken = convexTokenGetter(clerk)
    const signIn = typeof clerk?.signIn === 'function' ? () => clerk.signIn() : null

    ctx.registerSettingsPage({
      icon: 'cloud-download',
      id: 'import',
      render: () =>
        jsx(AgentChatImportPage, {
          getConvexToken,
          openExternal: url => ctx.os.openExternal(url),
          rest: ctx.rest,
          signIn
        }),
      // Imported chats become this agent's sessions.
      section: 'memory',
      title: ctx.i18n.t('title')
    })
  }
}

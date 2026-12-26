import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { editLearningNode, getLearningNode, getMemoryStatus, getStarmapGraph } from '@/hermes'
import { useI18n } from '@/i18n'
import type { StarmapGraph } from '@/types/hermes'

import { useHermesConfigRecord } from '../hooks/use-config-record'
import { PageCard, PageSection } from '../redesign/page-section'
import { getNested } from '../settings/helpers'
import { LearningNodeEditDialog, type LearningNodeEditing } from '../starmap/learning-node-edit-dialog'

import { agentPageHref } from './agent-page-route'
import { type AgentRouteOwner, agentSettingsKey } from './data'
import { useAgentOverviewCopy } from './overview-copy'
import { SheetError } from './overview-sheets'
import { agentSettingsFullHref } from './settings-routes'

export interface AboutYouFact {
  body: string
  id: string
  title: string
}

/** The USER.md entries of a learning graph, each under the node id its edit names
 *  (`memory:profile:<index>:<fingerprint>`, the index counting MEMORY.md cards first). */
export function aboutYouFacts(graph: StarmapGraph): AboutYouFact[] {
  return graph.nodes.flatMap(node => {
    const [kind, source, index] = node.id.split(':')
    const card = graph.memory[Number(index)]

    if (kind !== 'memory' || source !== 'profile' || card?.source !== 'profile') {
      return []
    }

    return [{ body: card.body, id: node.id, title: card.title }]
  })
}

const aboutYouKey = (owner: AgentRouteOwner) => [...agentSettingsKey(owner), 'about-you'] as const

/** What I know about you: this agent's saved facts about the user (USER.md), each editable in
 *  place, beside the notes an external memory provider keeps on its own. Every read and write is
 *  the page OWNER's, never the active profile's: the route remounts per owner, and each query is
 *  keyed by it, so a late answer for another agent can never paint here. */
export function AboutYouPage({ owner }: { owner: AgentRouteOwner }) {
  const { t } = useI18n()
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const config = useHermesConfigRecord(owner)
  // Any chat can save a fact (the memory tool writes USER.md), so opening the page always reads
  // the file again rather than trusting the app-wide minute of cache.
  const facts = useQuery({
    queryFn: () => getStarmapGraph(owner).then(aboutYouFacts),
    queryKey: aboutYouKey(owner),
    staleTime: 0
  })

  const memory = useQuery({
    queryFn: () => getMemoryStatus(owner),
    queryKey: [...agentSettingsKey(owner), 'memory-status'],
    staleTime: 0
  })

  const [editing, setEditing] = useState<LearningNodeEditing | null>(null)
  const [opening, setOpening] = useState<null | string>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<null | string>(null)

  const openEdit = async (fact: AboutYouFact) => {
    setOpening(fact.id)
    setError(null)

    try {
      const detail = await getLearningNode(fact.id, owner)
      setEditing({ content: detail.content, id: fact.id, label: fact.title })
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setOpening(null)
    }
  }

  const save = async () => {
    if (!editing || saving) {
      return
    }

    setSaving(true)
    setError(null)

    try {
      const res = await editLearningNode(editing.id, editing.content, owner)

      if (!res.ok) {
        throw new Error(res.message)
      }

      setEditing(null)
      await queryClient.invalidateQueries({ queryKey: aboutYouKey(owner) })
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSaving(false)
    }
  }

  if (facts.isPending) {
    return <PageLoader />
  }

  const off = getNested(config.data ?? {}, 'memory.user_profile_enabled') === false
  const provider = memory.data?.active?.trim() ?? ''

  return (
    <div className="agent-collection" data-slot="about-you">
      {facts.isError && (
        <SheetError message={copy.loadFailed} onRetry={() => void facts.refetch()} retryLabel={copy.retry} />
      )}
      {error && !editing && <p role="alert">{error}</p>}
      {off && (
        <p className="agent-collection-note" data-slot="about-you-off">
          {copy.aboutYouOff}{' '}
          <button
            className="agent-sheet-more"
            onClick={() => navigate(agentPageHref(owner, { collection: 'memory', kind: 'collection' }))}
            type="button"
          >
            {copy.memorySettings}
          </button>
        </p>
      )}
      {facts.data && (
        <PageSection heading="h3" title={copy.aboutYouFacts}>
          <PageCard className="agent-overview-card">
            {facts.data.length === 0 ? (
              <p className="agent-collection-empty">{copy.aboutYouEmpty}</p>
            ) : (
              facts.data.map(fact => (
                <div className="agent-collection-row" data-slot="about-you-fact" key={fact.id}>
                  <span className="agent-collection-row-text">
                    <span className="agent-collection-row-title">{fact.body}</span>
                  </span>
                  <Button
                    disabled={opening !== null}
                    loading={opening === fact.id}
                    onClick={() => void openEdit(fact)}
                    size="sm"
                    variant="secondary"
                  >
                    {copy.edit}
                  </Button>
                </div>
              ))
            )}
          </PageCard>
        </PageSection>
      )}
      {provider && (
        <PageSection heading="h3" title={copy.aboutYouExternalTitle(provider)}>
          <p className="agent-collection-note" data-slot="about-you-external">
            {copy.aboutYouExternalDescription(provider)}
          </p>
        </PageSection>
      )}
      {provider && (
        <button className="agent-sheet-more" onClick={() => navigate(agentSettingsFullHref(owner, 'memory'))} type="button">
          {copy.memorySettings}
          <Codicon aria-hidden name="chevron-right" />
        </button>
      )}
      <LearningNodeEditDialog
        editing={editing}
        error={error}
        filePath="USER.md"
        labels={{
          cancel: t.common.cancel,
          save: t.common.save,
          saving: t.common.saving,
          title: () => copy.aboutYouEditTitle
        }}
        onCancel={() => {
          setEditing(null)
          setError(null)
        }}
        onChange={content => setEditing(prev => (prev ? { ...prev, content } : prev))}
        onSave={() => void save()}
        saving={saving}
      />
    </div>
  )
}

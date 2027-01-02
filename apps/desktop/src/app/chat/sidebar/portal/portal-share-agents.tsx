import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { agentBackendProfile } from '@/store/fleet-roster'

import type { SimplifiedAgent } from '../use-simplified-agents'

/** The backend profile a roster row actually addresses (`targetProfile` wins on SSH aliases). */
export function backendProfileOf(agent: Pick<SimplifiedAgent, 'connectionId' | 'profile' | 'targetProfile'>): string {
  const profile =
    agent.targetProfile ||
    agentBackendProfile({ connectionId: agent.connectionId, profile: agent.profile }) ||
    agent.profile

  return (profile || 'default').trim() || 'default'
}

/** Same-machine comparison: the local machine is `null` in owner keys and `'local'` in the roster. */
export function agentsOnMachine(
  agents: readonly SimplifiedAgent[],
  connectionId: null | string | undefined
): SimplifiedAgent[] {
  const target = connectionId?.trim() && connectionId.trim() !== 'local' ? connectionId.trim() : 'local'
  const seen = new Set<string>()

  return agents.filter(agent => {
    const agentConnection = agent.connectionId?.trim()
    const sameMachine = (agentConnection && agentConnection !== 'local' ? agentConnection : 'local') === target
    const profile = backendProfileOf(agent).toLowerCase()

    if (!sameMachine || seen.has(profile)) {
      return false
    }

    seen.add(profile)

    return true
  })
}

/** A project visible from more than one agent on this machine. */
export function isSharedProject(project: { agents?: readonly string[] | null }): boolean {
  return Array.isArray(project.agents) && project.agents.length > 1
}

interface ShareAgentsDialogProps {
  agents: readonly SimplifiedAgent[]
  /** Already-attached backend profile names. */
  selected: readonly string[]
  title: string
  hint: string
  open: boolean
  onClose: () => void
  onSave: (agents: string[]) => void
}

/** Compact multi-select checklist of the agents on one machine. */
export function ShareAgentsDialog({ agents, hint, onClose, onSave, open, selected, title }: ShareAgentsDialogProps) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const [checked, setSelected] = useState<ReadonlySet<string>>(() => new Set(selected))
  const selectedKey = [...selected].sort().join('\u0000')

  useEffect(() => {
    if (open) {
      setSelected(new Set(selectedKey ? selectedKey.split('\u0000') : []))
    }
  }, [open, selectedKey])

  const visibleProfiles = agents.map(backendProfileOf)
  const allProfiles = [...new Set([...selected, ...visibleProfiles])]
  const canUncheck = (profile: string) => !checked.has(profile) || checked.size > 1

  const toggle = (profile: string) => {
    setSelected(current => {
      const next = new Set(current)

      if (next.has(profile)) {
        if (next.size > 1) {
          next.delete(profile)
        }
      } else {
        next.add(profile)
      }

      return next
    })
  }

  return (
    <Dialog onOpenChange={next => !next && onClose()} open={open}>
      <DialogContent className="sm:max-w-sm" data-slot="portal-share-agents-dialog">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{hint}</DialogDescription>
        </DialogHeader>
        <div aria-label={title} className="portal-share-agents-list" data-slot="portal-share-agents-list" role="group">
          {agents.map(agent => {
            const profile = backendProfileOf(agent)
            const isChecked = checked.has(profile)

            return (
              <label className="portal-share-agent-row" data-slot="portal-share-agent-row" key={agent.id}>
                <Checkbox
                  aria-label={agent.label}
                  checked={isChecked}
                  disabled={isChecked && !canUncheck(profile)}
                  onCheckedChange={() => toggle(profile)}
                />
                <span className="portal-share-agent-label">{agent.label}</span>
                <span className="portal-share-agent-profile">{profile}</span>
              </label>
            )
          })}
        </div>
        {checked.size === 0 ? (
          <p className="portal-share-agent-required" role="alert">
            {p.shareAgentsRequired}
          </p>
        ) : null}
        <DialogFooter>
          <Button onClick={onClose} type="button" variant="outline">
            {t.common.cancel}
          </Button>
          <Button
            disabled={checked.size === 0}
            onClick={() => onSave(allProfiles.filter(profile => checked.has(profile)))}
            type="button"
          >
            <Codicon aria-hidden name="check" size="0.875rem" />
            {p.shareAgentsSave}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Checkbox } from '@/components/ui/checkbox'
import { useI18n } from '@/i18n'
import {
  $portalProjectSharingSupport,
  ownerSupportsProjectSharing,
  type PortalCreateProjectRequest
} from '@/store/portal-projects'

import { useSimplifiedAgents } from '../use-simplified-agents'

import { usePortalProjectsCopy } from './portal-projects-copy'
import { agentsOnMachine, backendProfileOf } from './portal-share-agents'

interface CreateProjectShareFieldProps {
  agents: ReturnType<typeof useSimplifiedAgents>['agents']
  ownerProfile: string
  selected: readonly string[]
  onToggle: (profile: string) => void
}

/** Optional multi-agent checklist in the New project dialog; the creator stays locked on. */
export function CreateProjectShareField({ agents, onToggle, ownerProfile, selected }: CreateProjectShareFieldProps) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const copy = usePortalProjectsCopy()
  const selectedProfiles = new Set(selected.map(profile => profile.toLowerCase()))
  const owner = ownerProfile.trim().toLowerCase()

  return (
    <div className="portal-create-project-folder" data-slot="portal-create-project-share">
      <div className="portal-create-project-label-row">
        <span className="portal-create-project-label">{p.createShareAgents}</span>
        <span className="portal-create-project-counter">{copy.optionalLabel}</span>
      </div>
      <div aria-label={p.createShareAgents} className="portal-share-agents-list" role="group">
        {agents.map(agent => {
          const profile = backendProfileOf(agent)
          const checked = selectedProfiles.has(profile.toLowerCase())
          const locked = profile.toLowerCase() === owner

          return (
            <label className="portal-share-agent-row" data-slot="portal-create-share-agent" key={agent.id}>
              <Checkbox
                aria-label={agent.label}
                checked={checked}
                disabled={locked || (checked && selected.length <= 1)}
                onCheckedChange={() => onToggle(profile)}
              />
              <span className="portal-share-agent-label">{agent.label}</span>
              <span className="portal-share-agent-profile">{profile}</span>
            </label>
          )
        })}
      </div>
      <p className="portal-create-project-hint">{p.createShareHint}</p>
    </div>
  )
}

/** Share state for the New project dialog (extracted so the modal stays under the CC cap). */
export function useCreateProjectShareState(request: PortalCreateProjectRequest | null) {
  const { agents } = useSimplifiedAgents([])
  const support = useStore($portalProjectSharingSupport)
  const [sharedAgents, setSharedAgents] = useState<string[]>([])

  useEffect(() => {
    setSharedAgents(request ? [request.owner.profile] : [])
  }, [request])

  const machineAgents = request ? agentsOnMachine(agents, request.owner.connectionId) : []
  const canShare = request
    ? machineAgents.length >= 2 && ownerSupportsProjectSharing(request.owner, support)
    : false

  const toggle = (profile: string) => {
    setSharedAgents(current => {
      const owner = request?.owner.profile.toLowerCase()
      const normalized = profile.toLowerCase()

      if (normalized === owner) {
        return current
      }

      if (current.some(name => name.toLowerCase() === normalized)) {
        return current.length > 1 ? current.filter(name => name.toLowerCase() !== normalized) : current
      }

      return [...current, profile]
    })
  }

  return { canShare, machineAgents, sharedAgents, toggle }
}

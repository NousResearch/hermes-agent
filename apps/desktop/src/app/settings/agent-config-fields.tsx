import './agent-config-fields.css'

import type { ReactNode } from 'react'

import { useI18n } from '@/i18n'
import type { ConfigFieldSchema } from '@/types/hermes'

import { useAgentSettingsEditorCopy } from '../agent-settings/settings-copy'
import { type AgentSettingsLayoutCopy, useAgentSettingsLayoutCopy } from '../agent-settings/settings-layout-copy'

import { ListRow } from './primitives'
import { SettingsCard, SettingsDisclosure, SettingsGroup } from './settings-card'

type GroupLabel = keyof AgentSettingsLayoutCopy['groups'] | 'conversation' | 'listening' | 'speaking'
type SummaryKey = keyof AgentSettingsLayoutCopy['summaries']

// The primary cards each agent page draws (Figma 895:*); every other field of the section goes
// under the page's Advanced disclosure.
const PRIMARY_GROUPS: Record<string, readonly { label: GroupLabel; keys: readonly string[]; voice?: true }[]> = {
  chat: [
    {
      label: 'responses',
      keys: [
        'display.personality',
        'display.show_reasoning',
        'timezone',
        'agent.image_input_mode',
        'agent.pdf_input_mode',
        'agent.audio_input_mode',
        'agent.video_input_mode'
      ]
    }
  ],
  memory: [
    { label: 'memory', keys: ['memory.memory_enabled', 'memory.user_profile_enabled', 'memory.provider'] },
    { label: 'longChats', keys: ['context.engine', 'compression.enabled'] }
  ],
  voice: [
    { label: 'conversation', keys: ['voice.voice_chat_mode', 'voice.greeting', 'voice.instructions'] },
    { label: 'listening', keys: ['stt.enabled', 'stt.provider'] },
    { label: 'speaking', keys: ['voice.auto_tts', 'tts.provider'], voice: true }
  ],
  workspace: [{ label: 'project', keys: ['terminal.cwd', 'code_execution.mode'] }],
  advanced: [{ label: 'execution', keys: ['terminal.backend', 'agent.max_turns'] }]
}

const SUMMARIES: Record<string, SummaryKey> = {
  chat: 'chat',
  memory: 'memory',
  workspace: 'workspace',
  advanced: 'limits'
}

type FieldEntry = [string, ConfigFieldSchema]

interface AgentConfigFieldsProps {
  sectionId: string
  fields: FieldEntry[]
  renderField: (field: FieldEntry) => ReactNode
  /** Draws one group's rows; a page with more than plain rows brings its own. */
  renderCard?: (fields: FieldEntry[], className: string) => ReactNode
  /** Section reference content filed at the top of Advanced (memory's provider status). */
  advancedExtra?: ReactNode
  /** The image field of the execution backend in use: it sits right under the backend picker. */
  backendImage?: string
}

export function AgentConfigFields({
  advancedExtra,
  backendImage,
  sectionId,
  fields,
  renderField,
  renderCard = (list, className) => <SettingsCard className={className}>{list.map(renderField)}</SettingsCard>
}: AgentConfigFieldsProps) {
  const { t } = useI18n()
  const c = useAgentSettingsEditorCopy()
  const layout = useAgentSettingsLayoutCopy()
  const definitions = PRIMARY_GROUPS[sectionId]

  if (!definitions) {
    return <div className="grid gap-1">{fields.map(renderField)}</div>
  }

  const byKey = new Map(fields.map(field => [field[0], field]))

  const groups = definitions.map(group => {
    const keys = group.keys.flatMap(key => (key === 'terminal.backend' && backendImage ? [key, backendImage] : [key]))

    const selected = keys.flatMap(key => {
      const field = byKey.get(key)

      return field ? [field] : []
    })

    if (group.voice) {
      selected.push(...fields.filter(([key]) => key.startsWith('tts.') && /\.voice(?:_id)?$/.test(key)))
    }

    const label =
      group.label === 'conversation' || group.label === 'listening' || group.label === 'speaking'
        ? c.voiceGroups[group.label]
        : layout.groups[group.label]

    return { key: group.label, label, fields: selected }
  })

  const primaryKeys = new Set(groups.flatMap(group => group.fields.map(([key]) => key)))
  const advanced = fields.filter(([key]) => !primaryKeys.has(key))

  const summaryKey = SUMMARIES[sectionId]
  const summary = sectionId === 'voice' ? c.voiceAdvancedDescription : summaryKey && layout.summaries[summaryKey]

  return (
    <div className="agent-config-fields">
      {groups
        .filter(group => group.fields.length > 0)
        .map(group => (
          <SettingsGroup key={group.key} title={group.label}>
            {renderCard(group.fields, 'agent-config-card')}
          </SettingsGroup>
        ))}
      {(advanced.length > 0 || sectionId === 'voice' || advancedExtra) && (
        <SettingsDisclosure
          count={advanced.length || undefined}
          description={summary}
          title={t.settings.sections.advanced}
        >
          {advancedExtra}
          {sectionId === 'voice' && (
            <ListRow
              description={t.settings.config.voiceShortcutHintDesc}
              title={t.settings.config.voiceShortcutHintTitle}
            />
          )}
          {advanced.map(renderField)}
        </SettingsDisclosure>
      )}
    </div>
  )
}

import { useQuery } from '@tanstack/react-query'

import { DataPath, type PathOptions } from './data-path'
import { useWorkflowHost } from './host'
import type { ChannelInput, StepConfig } from './model'

interface ChannelSettingsProps {
  config: StepConfig
  change: (config: StepConfig) => void
  connection: string
  profile: string
  options: PathOptions
}

interface BindingProps {
  label: string
  value?: ChannelInput
  options: PathOptions
  change: (value: ChannelInput) => void
  multiline?: boolean
  placeholder?: string
}

const sources = [
  { value: 'literal', label: 'Fixed value' },
  { value: 'path', label: 'From workflow' }
]

function Binding({ label, value = '', change, options, multiline, placeholder }: BindingProps) {
  const { Input, Select, Textarea } = useWorkflowHost()
  return (
    <fieldset className="workflows-channel-field">
      <legend>{label}</legend>
      <Select
        change={source => change(source === 'path' ? { path: '' } : '')}
        label={label + ' source'}
        options={sources}
        value={typeof value === 'string' ? 'literal' : 'path'}
      />
      {typeof value !== 'string' ? (
        <DataPath change={path => change({ path })} label={label + ' path'} options={options} value={value.path} />
      ) : multiline ? (
        <Textarea aria-label={label} onChange={event => change(event.target.value)} rows={5} value={value} />
      ) : (
        <Input
          aria-label={label}
          onChange={event => change(event.target.value)}
          placeholder={placeholder}
          value={value}
        />
      )}
    </fieldset>
  )
}

const destinations: Record<string, { label: string; placeholder?: string }> = {
  sms: { label: 'Phone number', placeholder: '+12025550123' },
  email: { label: 'Email address', placeholder: 'name@example.com' },
  matrix: { label: 'Room or user ID', placeholder: '!room:example.com' },
  slack: { label: 'Channel or user ID' },
  discord: { label: 'Channel ID' },
  telegram: { label: 'Chat ID' }
}

/** Load adapters for the workflow owner only when a Channel node is selected. */
export function ChannelSettings({ config, change, connection, profile, options }: ChannelSettingsProps) {
  const { request, Select } = useWorkflowHost()
  const channels = useQuery({
    queryKey: ['workflow-channels', connection, profile],
    queryFn: () => request<{ value: string; label: string }[]>('/channels'),
    retry: false
  })
  const platform = config.platform ?? ''
  const choices = channels.data ?? []
  const missing = platform && !choices.some(item => item.value === platform)
  const destination = Object.hasOwn(destinations, platform) ? destinations[platform] : { label: 'Recipient or chat ID' }
  return (
    <>
      <div className="workflows-field">
        <span>Channel</span>
        <Select
          change={next => change({ title: config.title, platform: next, body: config.body })}
          disabled={!choices.length}
          label="Channel"
          options={missing ? [{ value: platform, label: platform + ' (unavailable)' }, ...choices] : choices}
          placeholder={channels.isPending ? 'Loading channels…' : 'Choose a channel'}
          value={platform}
        />
      </div>
      {channels.isError ? <small role="alert">Could not load channels for this profile.</small> : null}
      {channels.isSuccess && !choices.length && <small>Configure a messaging channel for this profile first.</small>}
      {platform && (
        <>
          <Binding
            {...destination}
            change={recipient => change({ ...config, recipient })}
            options={options}
            value={config.recipient}
          />
          {typeof config.recipient === 'object' && (
            <small>Use a trusted source for the recipient. Live runs send to the resolved address.</small>
          )}
          {platform === 'email' && (
            <Binding
              change={subject => change({ ...config, subject: subject || undefined })}
              label="Subject"
              options={options}
              placeholder="Use default subject"
              value={config.subject}
            />
          )}
          <Binding
            change={body => change({ ...config, body })}
            label="Message"
            multiline
            options={options}
            value={config.body}
          />
          <small>Test runs check these fields without sending a message.</small>
        </>
      )}
    </>
  )
}

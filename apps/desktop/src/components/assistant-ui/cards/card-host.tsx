import type { CardAction, CardField } from '@hermes/shared'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { answerCard, type ChatCard, isCardSettled } from '@/store/cards'

import { CardShell } from './card-shell'
import { ConnectBody } from './connect-body'
import { GrantBody } from './grant-body'

export function CardHost({ card }: { card: ChatCard }) {
  if (card.card.type === 'connect') {
    return <ConnectBody card={card} />
  }

  if (isCardSettled(card)) {
    return card.outcome ? (
      <p className="my-1 text-sm text-(--ui-text-secondary)" data-card-outcome={card.state}>
        {card.outcome}
      </p>
    ) : null
  }

  return card.card.type === 'grant' ? <GrantBody card={card} data={card.card.data} /> : <ViewBody card={card} />
}

const VARIANTS = { decline: 'ghost', primary: 'default', secondary: 'secondary' } as const

function ViewBody({ card }: { card: ChatCard }) {
  const { actions = [], facts = [], fields = [] } = card.view

  const [values, setValues] = useState<Record<string, boolean | string>>(() =>
    Object.fromEntries(fields.map(field => [field.id, field.value ?? (field.kind === 'toggle' ? false : '')]))
  )

  const submits = (action: CardAction) => fields.filter(field => action.fields?.includes(field.id) ?? true)

  const submit = (action: CardAction) => {
    if (action.kind === 'open_url' && card.view.link) {
      void window.hermesDesktop?.openExternal(card.view.link.url)
    }

    answerCard(card, action.id, Object.fromEntries(submits(action).map(field => [field.id, values[field.id]])))
  }

  const waiting = card.requestId === null

  return (
    <CardShell card={card} detail={card.view.detail}>
      {facts.length > 0 ? (
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 text-sm">
          {facts.map(fact => (
            <div className="contents" key={fact.label}>
              <dt className="text-(--ui-text-tertiary)">{fact.label}</dt>
              <dd>{fact.value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      {fields.map(field => (
        <CardInput
          field={field}
          key={field.id}
          onChange={value => setValues(current => ({ ...current, [field.id]: value }))}
          value={values[field.id]}
        />
      ))}
      <div className="flex gap-2">
        {actions.map(action => (
          <Button
            disabled={
              waiting ||
              (action.role !== 'decline' && submits(action).some(field => field.required && values[field.id] === ''))
            }
            key={action.id}
            onClick={() => (action.role === 'decline' ? answerCard(card, action.id) : submit(action))}
            size="sm"
            variant={VARIANTS[action.role]}
          >
            {action.label}
          </Button>
        ))}
      </div>
    </CardShell>
  )
}

interface CardInputProps {
  field: CardField
  onChange: (value: boolean | string) => void
  value: boolean | string | undefined
}

function CardInput({ field, onChange, value }: CardInputProps) {
  if (field.kind === 'toggle') {
    return (
      <label className="flex items-center gap-2 text-sm">
        <input checked={value === true} onChange={event => onChange(event.target.checked)} type="checkbox" />
        {field.label}
      </label>
    )
  }

  const text = typeof value === 'string' ? value : ''

  return (
    <label className="grid gap-1 text-sm">
      {field.label}
      {field.kind === 'select' ? (
        <select className="h-8 rounded-md bg-transparent" onChange={event => onChange(event.target.value)} value={text}>
          <option value="" />
          {field.options?.map(option => (
            <option key={option}>{option}</option>
          ))}
        </select>
      ) : (
        <Input
          autoComplete="off"
          onChange={event => onChange(event.target.value)}
          type={field.kind === 'secret' ? 'password' : 'text'}
          value={text}
        />
      )}
    </label>
  )
}

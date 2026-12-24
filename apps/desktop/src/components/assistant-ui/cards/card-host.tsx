import type { CardField } from '@hermes/shared'
import { type FC, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { answerCard, type ChatCard, isCardSettled } from '@/store/cards'

import { CardShell } from './card-shell'
import { GrantBody } from './grant-body'

/** A type that draws itself; every other type is drawn from its `view`. */
const BODIES: Partial<Record<ChatCard['card']['type'], FC<{ card: ChatCard }>>> = { grant: GrantBody }

export function CardHost({ card }: { card: ChatCard }) {
  if (isCardSettled(card)) {
    return card.outcome ? (
      <p className="my-1 text-sm text-(--ui-text-secondary)" data-card-outcome={card.state}>
        {card.outcome}
      </p>
    ) : null
  }

  const Body = BODIES[card.card.type] ?? ViewBody

  return <Body card={card} />
}

const VARIANTS = { decline: 'ghost', primary: 'default', secondary: 'secondary' } as const

function ViewBody({ card }: { card: ChatCard }) {
  const { actions = [], facts = [], fields = [] } = card.view

  const [values, setValues] = useState<Record<string, boolean | string>>(() =>
    Object.fromEntries(fields.map(field => [field.id, field.value ?? (field.kind === 'toggle' ? false : '')]))
  )

  const missing = fields.some(field => field.required && values[field.id] === '')
  const waiting = card.requestId === null

  return (
    <CardShell card={card}>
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
            disabled={waiting || (missing && action.role !== 'decline')}
            key={action.id}
            onClick={() => answerCard(card, action.id, action.role === 'decline' ? {} : values)}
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

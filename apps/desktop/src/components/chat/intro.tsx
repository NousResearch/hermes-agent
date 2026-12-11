import { useState } from 'react'

import { useI18n } from '@/i18n'
import { capitalize, normalize } from '@/lib/text'

import introCopyJsonl from './intro-copy.jsonl?raw'
import { Wing } from './wing'

type IntroCopy = {
  headline: string
  body: string
}

type IntroCopyRecord = IntroCopy & {
  personality: string
}

export type IntroProps = {
  personality?: string
  seed?: number
}

const NEUTRAL_PERSONALITIES = new Set(['', 'default', 'none', 'neutral'])

const FALLBACK_COPY: IntroCopy[] = [
  {
    headline: 'What are we moving today?',
    body: "Send a bug, branch, plan, or rough idea. I'll inspect the repo and turn it into the next concrete step."
  },
  {
    headline: "What's on your mind?",
    body: "Bring the code, question, or stuck part. I'll read the room before making changes."
  },
  {
    headline: 'What should Hermes look at?',
    body: "Send the task, failing path, or half-formed plan. I'll help turn it into action."
  },
  {
    headline: 'Where should we start?',
    body: "Bring the problem, goal, or file. I'll inspect first and keep the next step concrete."
  },
  {
    headline: 'What needs attention?',
    body: "Send the context you have. I'll help sort it into a plan or a fix."
  }
]

const TR_FALLBACK_COPY: IntroCopy[] = [
  {
    headline: 'Bugün neyi ilerletiyoruz?',
    body: 'Bir hatayı, dalı, planı veya kabataslak bir fikri gönderin. Depoyu inceleyip onu bir sonraki somut adıma dönüştüreyim.'
  },
  {
    headline: 'Aklınızda ne var?',
    body: 'Kodu, soruyu veya takıldığınız yeri getirin. Değişiklik yapmadan önce ortama bakayım.'
  },
  {
    headline: 'Hermes neye baksın?',
    body: 'Görevi, başarısız yolu veya yarım kalmış planı gönderin. Eyleme dönüştürmenize yardım edeyim.'
  },
  {
    headline: 'Nereden başlayalım?',
    body: 'Sorunu, hedefi veya dosyayı getirin. Önce inceleyeyim ve bir sonraki adımı somut tutayım.'
  },
  {
    headline: 'Ne ilgiye ihtiyaç duyuyor?',
    body: 'Elinizdeki bağlamı gönderin. Onu bir plana ya da düzeltmeye çevirmenize yardım edeyim.'
  }
]

const TR_NONE_BODIES: string[] = [
  'Bir hatayı, dalı, planı veya kabataslak bir fikri gönderin. Depoyu inceleyip onu bir sonraki somut adıma dönüştüreyim.',
  'Kodu, soruyu veya takıldığınız yeri getirin. Değişiklik yapmadan önce ortama bakayım.',
  'Görevi, başarısız yolu veya yarım kalmış planı gönderin. Eyleme dönüştürmenize yardım edeyim.',
  'Sorunu, hedefi veya dosyayı getirin. Önce inceleyeyim ve bir sonraki adımı somut tutayım.',
  'Elinizdeki bağlamı gönderin. Onu bir plana ya da düzeltmeye çevirmenize yardım edeyim.'
]

function trFallbackCopyForPersonality(personalityKey: string): IntroCopy[] {
  if (NEUTRAL_PERSONALITIES.has(personalityKey)) {
    return TR_FALLBACK_COPY
  }

  const label = titleize(personalityKey)

  return [
    {
      headline: `${label} modu açık. Neyin üzerinde çalışalım?`,
      body: 'Görevi, dosyayı ya da kabataslak fikri gönderin. Yapılandırdığınız üslubu kullanayım ve işi bu depoya bağlı tutayım.'
    },
    {
      headline: `${label} Hermes’in neyi görmesi gerekiyor?`,
      body: 'Bağlamı ya da takıldığınız yeri getirin. Yapılandırdığınız kişiliğe uyum sağlayayım.'
    },
    {
      headline: `${label} modu hazır.`,
      body: 'Sorunu, dosyayı ya da fikri gönderin. Yapılandırdığınız kişiliği izleyeyim.'
    },
    {
      headline: `${label} Hermes neyi ele alsın?`,
      body: 'Görevi buraya bırakın. İşi bu depoya bağlı tutayım.'
    },
    {
      headline: 'Nereden başlayalım?',
      body: `Bağlamı verin, ${label} modunda yanıtlayayım.`
    }
  ]
}

function normalizeKey(value?: string): string {
  return normalize(value)
}

function titleize(value: string): string {
  return value
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map(capitalize)
    .join(' ')
}

function isIntroCopyRecord(value: unknown): value is IntroCopyRecord {
  if (!value || typeof value !== 'object') {
    return false
  }

  const record = value as Record<string, unknown>

  return (
    typeof record.personality === 'string' &&
    typeof record.headline === 'string' &&
    typeof record.body === 'string' &&
    Boolean(record.personality.trim()) &&
    Boolean(record.headline.trim()) &&
    Boolean(record.body.trim())
  )
}

function parseIntroCopy(raw: string): Record<string, IntroCopy[]> {
  const byPersonality: Record<string, IntroCopy[]> = {}

  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim()

    if (!trimmed) {
      continue
    }

    try {
      const parsed: unknown = JSON.parse(trimmed)

      if (!isIntroCopyRecord(parsed)) {
        continue
      }

      const key = normalizeKey(parsed.personality)
      byPersonality[key] ??= []
      byPersonality[key].push({
        headline: parsed.headline.trim(),
        body: parsed.body.trim()
      })
    } catch {
      // Bad generated copy should not break the whole desktop app.
    }
  }

  return byPersonality
}

const INTRO_COPY_BY_PERSONALITY = parseIntroCopy(introCopyJsonl)

function neutralCopy(): IntroCopy[] {
  return INTRO_COPY_BY_PERSONALITY.none || INTRO_COPY_BY_PERSONALITY.default || FALLBACK_COPY
}

function fallbackCopyForPersonality(personalityKey: string): IntroCopy[] {
  if (NEUTRAL_PERSONALITIES.has(personalityKey)) {
    return neutralCopy()
  }

  const label = titleize(personalityKey)

  return [
    {
      headline: `${label} mode is on. What should we work on?`,
      body: "Send the task, file, or rough idea. I'll use your configured voice and keep the work grounded in this repo."
    },
    {
      headline: `What does ${label} Hermes need to see?`,
      body: "Bring the context or the stuck part. I'll adapt to your configured personality."
    },
    {
      headline: `${label} mode is ready.`,
      body: "Send the problem, file, or idea. I'll follow the personality you've configured."
    },
    {
      headline: `What should ${label} Hermes tackle?`,
      body: "Drop the task here. I'll keep the work grounded in the repo."
    },
    {
      headline: 'Where should we begin?',
      body: `Give me the context and I'll answer in ${label} mode.`
    }
  ]
}

function pickCopy(copies: IntroCopy[], seed = 0): IntroCopy {
  return copies[Math.abs(seed) % copies.length] || FALLBACK_COPY[0]
}

function resolveCopy(personality?: string, seed?: number, isTr = false): IntroCopy {
  const personalityKey = normalizeKey(personality)

  if (isTr) {
    return pickCopy(trFallbackCopyForPersonality(personalityKey), seed)
  }

  const copies = NEUTRAL_PERSONALITIES.has(personalityKey)
    ? INTRO_COPY_BY_PERSONALITY[personalityKey] || neutralCopy()
    : INTRO_COPY_BY_PERSONALITY[personalityKey] || fallbackCopyForPersonality(personalityKey)

  return pickCopy(copies, seed)
}

export function Intro({ personality, seed }: IntroProps) {
  const [mountSeed] = useState(() => Math.floor(Math.random() * 100000))
  const { locale, t } = useI18n()
  const isTr = locale === 'tr'
  const rotationSeed = mountSeed + (seed ?? 0)
  const copy = resolveCopy(personality, rotationSeed, isTr)
  const key = normalizeKey(personality)

  const bodies = isTr
    ? NEUTRAL_PERSONALITIES.has(key)
      ? TR_NONE_BODIES
      : [copy.body]
    : (t.intro.stock[key] ??
      (NEUTRAL_PERSONALITIES.has(key) ? t.intro.stock.none : t.intro.custom(personality || '')))

  const body = bodies?.[Math.abs(rotationSeed) % bodies.length] ?? copy.body

  return (
    <div
      className="pointer-events-none flex w-full min-w-0 flex-col items-center justify-center px-0.5 py-6 text-center text-muted-foreground sm:px-6 lg:px-8"
      data-slot="aui_intro"
    >
      <div className="w-full min-w-0">
        <Wing className="mb-3" />

        <p className="m-0 text-center leading-normal tracking-tight">{body}</p>
      </div>
    </div>
  )
}

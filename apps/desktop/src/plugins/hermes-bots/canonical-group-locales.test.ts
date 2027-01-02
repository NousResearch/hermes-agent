import { expect, it } from 'vitest'

import { CANONICAL_GROUP_LOCALES } from './canonical-group-locales'
import { CROSS_GATEWAY_GROUP_LOCALES } from './cross-gateway-locales'
import { BOTS_LOCALES } from './i18n'

it.each([
  ['ja', 'ボット'],
  ['zh', '机器人'],
  ['zh-hant', '機器人']
] as const)('keeps translated bot terms joined to surrounding text in %s', (locale, term) => {
  for (const [key, text] of Object.entries(CANONICAL_GROUP_LOCALES[locale])) {
    expect(text, `${locale}.${key}`).not.toMatch(new RegExp(`\\s${term}|${term}\\s`))
  }
})


const localDevice = [
  ['en', 'this device', 'this device'],
  ['ja', 'このデバイス', 'このデバイス'],
  ['zh', '此设备', '此设备'],
  ['zh-hant', '此裝置', '此裝置'],
  ['ar', 'هذا الجهاز', 'هذا الجهاز'],
  ['ru', 'этом устройстве', 'это устройство'],
  ['fr', 'cet appareil', 'cet appareil'],
  ['de', 'diesem Gerät', 'Dieses Gerät'],
  ['es', 'este dispositivo', 'este dispositivo'],
  ['pt-br', 'neste dispositivo', 'este dispositivo']
] as const

it.each(localDevice)('uses natural local-device wording and preserves remote names (%s)', (locale, onDevice, device) => {
  const words = CROSS_GATEWAY_GROUP_LOCALES[locale]
  expect(words.runsOn('This device', true)).toContain(onDevice)
  expect(words.peerCheckFailed('This device', true)).toContain(device)
  expect(words.runsOn('Homelab')).toContain('Homelab')
  expect(words.peerCheckFailed('Homelab')).toContain('Homelab')
})

const bannedTerms = {
  en: /\brooms?\b|gateway[- ]groups?|group driver|canonical|hosted room|RoomLink/iu,
  ja: /ルーム|部屋|ゲートウェイ(?:の)?グループ|グループの実行機能|正規の(?:グループ|チャット)|ホスト型/iu,
  zh: /房间|网关群组|群组运行程序|规范群|托管房间/iu,
  'zh-hant': /群聊|房間|閘道群組|群組執行程式|規範群|託管房間/iu,
  ar: /غرف|مجموع(?:ة|ات) (?:ال)?بوابة|مشغ[ّ]?ل المجموعة|الدردشة الجماعية|(?:ال)?محادثة (?:ال)?جماعية/iu,
  ru: /комнат|групп[а-яё]* шлюза|исполнител[а-яё]* групп|драйвер[а-яё]*\s+групп[а-яё]*|каноническ/iu,
  fr: /chats? de groupe|\bsalons?\b|groupes? de (?:la )?passerelle|pilote de groupe|canonique/iu,
  de: /\b(?:gruppen|chat)?(?:raum|räume)|Gateway-Gruppe|Gruppentreiber|kanonisch/iu,
  es: /chats? grupal(?:es)?|(?<![\p{L}\p{M}])salas?(?![\p{L}\p{M}])|grupos? de (?:la )?pasarela|controlador de grupo|canónic/iu,
  'pt-br': /(?<![\p{L}\p{M}])salas?(?![\p{L}\p{M}])|grupos? (?:de|do) gateway|controlador de grupo|canônic/iu
} satisfies Record<keyof typeof BOTS_LOCALES, RegExp>

function visibleStrings(value: unknown): string[] {
  if (typeof value === 'string') {
    return [value]
  }

  if (typeof value === 'function') {
    return [0, 1, 2].map(count => value(count, count, count))
  }

  return Object.values(value as Record<string, unknown>).flatMap(visibleStrings)
}

it.each(Object.entries(BOTS_LOCALES))('uses consistent group chat wording in %s', (locale, bundle) => {
  for (const text of visibleStrings(bundle)) {
    expect(text).not.toMatch(bannedTerms.en)
    expect(text).not.toMatch(bannedTerms[locale as keyof typeof bannedTerms])
  }
})

it.each(Object.entries(CANONICAL_GROUP_LOCALES))('keeps the room Stop’s visible word inside its accessible name (%s)', (_locale, text) => {
  // Speech control selects a button by what it shows; the header's Stop shows `stopShort` and is named `stopGroup`.
  expect(text.stopGroup.toLocaleLowerCase()).toContain(text.stopShort.toLocaleLowerCase())
})

import type { BundledLocale } from './types'

export interface MidiCopy {
  play: string
  pause: string
  position: string
  unavailable: string
}

export const midiCopy: Record<BundledLocale, MidiCopy> = {
  en: {
    play: 'Play MIDI',
    pause: 'Pause MIDI',
    position: 'MIDI timeline position',
    unavailable: 'Audio playback is unavailable.'
  },
  de: {
    play: 'MIDI abspielen',
    pause: 'MIDI pausieren',
    position: 'MIDI-Wiedergabeposition',
    unavailable: 'Audiowiedergabe nicht verfügbar.'
  },
  es: {
    play: 'Reproducir MIDI',
    pause: 'Pausar MIDI',
    position: 'Posición de reproducción MIDI',
    unavailable: 'La reproducción de audio no está disponible.'
  },
  fr: {
    play: 'Lire le MIDI',
    pause: 'Mettre le MIDI en pause',
    position: 'Position de lecture MIDI',
    unavailable: 'Lecture audio indisponible.'
  },
  ru: {
    play: 'Воспроизвести MIDI',
    pause: 'Приостановить MIDI',
    position: 'Позиция воспроизведения MIDI',
    unavailable: 'Воспроизведение звука недоступно.'
  },
  ja: {
    play: 'MIDI を再生',
    pause: 'MIDI を一時停止',
    position: 'MIDI の再生位置',
    unavailable: '音声を再生できません。'
  },
  zh: {
    play: '播放 MIDI',
    pause: '暂停 MIDI',
    position: 'MIDI 播放位置',
    unavailable: '无法播放音频。'
  },
  'zh-hant': {
    play: '播放 MIDI',
    pause: '暫停 MIDI',
    position: 'MIDI 播放位置',
    unavailable: '無法播放音訊。'
  },
  ar: {
    play: 'تشغيل MIDI',
    pause: 'إيقاف MIDI مؤقتًا',
    position: 'موضع تشغيل MIDI',
    unavailable: 'تشغيل الصوت غير متاح.'
  }
}

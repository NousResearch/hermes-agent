import { RU_NOUN } from './ru_plural'
import type { BundledLocale } from './types'

export interface MidiCopy {
  play: string
  pause: string
  stop: string
  mute: string
  unmute: string
  position: string
  zoomIn: string
  zoomOut: string
  muteTrack: string
  solo: string
  roll: string
  incomplete: string
  invalid: string
  empty: string
  unavailable: string
  tracks: string
  notes: (count: number) => string
}

export const midiCopy: Record<BundledLocale, MidiCopy> = {
  en: {
    play: 'Play MIDI',
    pause: 'Pause MIDI',
    stop: 'Stop MIDI',
    mute: 'Mute MIDI',
    unmute: 'Unmute MIDI',
    position: 'MIDI timeline position',
    zoomIn: 'Zoom in piano roll',
    zoomOut: 'Zoom out piano roll',
    muteTrack: 'Mute',
    solo: 'Solo',
    roll: 'MIDI piano roll',
    incomplete: 'This MIDI preview may be incomplete.',
    invalid: 'Unable to preview MIDI file',
    empty: 'No notes in this MIDI file',
    unavailable: 'Audio playback is unavailable.',
    tracks: 'Tracks',
    notes: n => `${n} ${n === 1 ? 'note' : 'notes'}`
  },
  de: {
    play: 'MIDI abspielen',
    pause: 'MIDI pausieren',
    stop: 'MIDI stoppen',
    mute: 'MIDI stummschalten',
    unmute: 'MIDI-Ton einschalten',
    position: 'MIDI-Wiedergabeposition',
    zoomIn: 'Pianorolle vergrößern',
    zoomOut: 'Pianorolle verkleinern',
    muteTrack: 'Stumm',
    solo: 'Solo',
    roll: 'MIDI-Pianorolle',
    incomplete: 'Diese MIDI-Vorschau ist möglicherweise unvollständig.',
    invalid: 'MIDI-Vorschau nicht möglich',
    empty: 'Diese MIDI-Datei enthält keine Noten',
    unavailable: 'Audiowiedergabe nicht verfügbar.',
    tracks: 'Spuren',
    notes: n => `${n} ${n === 1 ? 'Note' : 'Noten'}`
  },
  es: {
    play: 'Reproducir MIDI',
    pause: 'Pausar MIDI',
    stop: 'Detener MIDI',
    mute: 'Silenciar MIDI',
    unmute: 'Activar sonido MIDI',
    position: 'Posición de reproducción MIDI',
    zoomIn: 'Ampliar el rollo de piano',
    zoomOut: 'Reducir el rollo de piano',
    muteTrack: 'Silenciar',
    solo: 'Solo',
    roll: 'Rollo de piano MIDI',
    incomplete: 'Es posible que esta vista previa MIDI esté incompleta.',
    invalid: 'No se puede previsualizar el archivo MIDI',
    empty: 'Este archivo MIDI no contiene notas',
    unavailable: 'La reproducción de audio no está disponible.',
    tracks: 'Pistas',
    notes: n => `${n} ${n === 1 ? 'nota' : 'notas'}`
  },
  fr: {
    play: 'Lire le MIDI',
    pause: 'Mettre le MIDI en pause',
    stop: 'Arrêter le MIDI',
    mute: 'Couper le son MIDI',
    unmute: 'Rétablir le son MIDI',
    position: 'Position de lecture MIDI',
    zoomIn: 'Agrandir le piano roll',
    zoomOut: 'Réduire le piano roll',
    muteTrack: 'Couper le son',
    solo: 'Solo',
    roll: 'Piano roll MIDI',
    incomplete: 'Cet aperçu MIDI est peut-être incomplet.',
    invalid: 'Aperçu MIDI indisponible',
    empty: 'Ce fichier MIDI ne contient aucune note',
    unavailable: 'Lecture audio indisponible.',
    tracks: 'Pistes',
    notes: n => `${n} ${n === 1 ? 'note' : 'notes'}`
  },
  ru: {
    play: 'Воспроизвести MIDI',
    pause: 'Приостановить MIDI',
    stop: 'Остановить MIDI',
    mute: 'Выключить звук MIDI',
    unmute: 'Включить звук MIDI',
    position: 'Позиция воспроизведения MIDI',
    zoomIn: 'Увеличить масштаб',
    zoomOut: 'Уменьшить масштаб',
    muteTrack: 'Без звука',
    solo: 'Соло',
    roll: 'Редактор нот MIDI',
    incomplete: 'Предпросмотр MIDI может быть неполным.',
    invalid: 'Не удалось открыть MIDI-файл',
    empty: 'В этом MIDI-файле нет нот',
    unavailable: 'Воспроизведение звука недоступно.',
    tracks: 'Дорожки',
    notes: n => `${n} ${RU_NOUN(n, 'нота', 'ноты', 'нот')}`
  },
  ja: {
    play: 'MIDI を再生',
    pause: 'MIDI を一時停止',
    stop: 'MIDI を停止',
    mute: 'MIDI をミュート',
    unmute: 'MIDI のミュートを解除',
    position: 'MIDI の再生位置',
    zoomIn: 'ピアノロールを拡大',
    zoomOut: 'ピアノロールを縮小',
    muteTrack: 'ミュート',
    solo: 'ソロ',
    roll: 'MIDI ピアノロール',
    incomplete: 'MIDI のプレビューに一部のデータが含まれていない可能性があります。',
    invalid: 'MIDI ファイルをプレビューできません',
    empty: 'この MIDI ファイルには音符がありません',
    unavailable: '音声を再生できません。',
    tracks: 'トラック',
    notes: n => `${n} 音`
  },
  zh: {
    play: '播放 MIDI',
    pause: '暂停 MIDI',
    stop: '停止 MIDI',
    mute: 'MIDI 静音',
    unmute: '取消 MIDI 静音',
    position: 'MIDI 播放位置',
    zoomIn: '放大钢琴卷帘',
    zoomOut: '缩小钢琴卷帘',
    muteTrack: '静音',
    solo: '独奏',
    roll: 'MIDI 钢琴卷帘',
    incomplete: '此 MIDI 预览可能不完整。',
    invalid: '无法预览 MIDI 文件',
    empty: '此 MIDI 文件没有音符',
    unavailable: '无法播放音频。',
    tracks: '音轨',
    notes: n => `${n} 个音符`
  },
  'zh-hant': {
    play: '播放 MIDI',
    pause: '暫停 MIDI',
    stop: '停止 MIDI',
    mute: 'MIDI 靜音',
    unmute: '取消 MIDI 靜音',
    position: 'MIDI 播放位置',
    zoomIn: '放大鋼琴捲軸',
    zoomOut: '縮小鋼琴捲軸',
    muteTrack: '靜音',
    solo: '獨奏',
    roll: 'MIDI 鋼琴捲軸',
    incomplete: '此 MIDI 預覽可能不完整。',
    invalid: '無法預覽 MIDI 檔案',
    empty: '此 MIDI 檔案沒有音符',
    unavailable: '無法播放音訊。',
    tracks: '音軌',
    notes: n => `${n} 個音符`
  },
  ar: {
    play: 'تشغيل MIDI',
    pause: 'إيقاف MIDI مؤقتًا',
    stop: 'إيقاف MIDI',
    mute: 'كتم MIDI',
    unmute: 'إلغاء كتم MIDI',
    position: 'موضع تشغيل MIDI',
    zoomIn: 'تكبير عرض النوتات',
    zoomOut: 'تصغير عرض النوتات',
    muteTrack: 'كتم',
    solo: 'عزف منفرد',
    roll: 'لوحة نوتات MIDI',
    incomplete: 'قد تكون معاينة MIDI هذه غير مكتملة.',
    invalid: 'تعذّرت معاينة ملف MIDI',
    empty: 'لا توجد نوتات في ملف MIDI',
    unavailable: 'تشغيل الصوت غير متاح.',
    tracks: 'المسارات',
    notes: n => `عدد النوتات: ${n}`
  }
}

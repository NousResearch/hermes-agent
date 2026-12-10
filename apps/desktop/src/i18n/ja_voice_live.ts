import type { VoiceLiveCopy } from './types_voice_live'

export const jaVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live（全二重、Hermes に委任）',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'Gemini Live を使うには、ツールとキーで Gemini API キーを追加してください',
  tapToResume: 'タップして再開',
  tapToResumeHint: 'システムが音声を一時停止しました。タップして音声チャットを再開します。',
  interrupt: '割り込み',
  speakerBargeIn: 'スピーカーからの割り込みを許可',
  speakerBargeInHint:
    'スピーカーで再生中でも、話しかけて返答を中断できます。スマートフォンではエコーを防ぐためヘッドホンを使ってください。',
  insecureContext:
    'ライブ音声には安全なページが必要です。このページを HTTPS で開くか（例: Tailscale Serve https://<device>.<tailnet>.ts.net）、SSH トンネル経由で 127.0.0.1 から開いてください。',
  noAudioContext: 'このブラウザではライブ音声を再生できません（Web Audio が利用できません）。',
  noMediaDevices: 'このブラウザではマイクを利用できません。',
  wakePauseFailed: 'ウェイクワードからマイクを解放できませんでした。もう一度お試しください。',
  sessionLost: 'Gemini Live 側でこの会話が失われました。「再試行」をタップすると新しい会話を始めます。',
  geminiKeyReady: 'Gemini キーが見つかりました。Gemini Live の準備ができています。',
  geminiKeyMissing:
    'Gemini API キーがまだありません。Gemini Live は GEMINI_LIVE_API_KEY、GEMINI_API_KEY、GOOGLE_API_KEY のいずれかを使います。OpenAI キーは不要です。',
  addGeminiKey: 'Gemini キーを追加',
  geminiEngineUnsupported: 'このバックエンドはまだ Gemini Live を提供していません。Hermes を更新してください。'
}

/** The `settings.fieldLabels.voice` and `settings.fieldDescriptions.voice` overlay. */
export const jaVoiceSettings = {
  fieldLabels: {
    maxRecordingSeconds: '最大録音時間',
    autoTts: '応答を読み上げる',
    geminiLive: {
      model: 'Gemini Live モデル',
      voice: 'Gemini Live 音声',
      thinkingLevel: 'Gemini Live 思考レベル',
      instructions: 'Gemini Live ペルソナ'
    }
  },
  fieldDescriptions: {
    autoTts: 'アシスタントの応答を自動で読み上げます。',
    geminiLive: {
      model:
        'Gemini Live のモデルです。カスタムのモデル ID も使えます。思考レベルで auto 以外（minimal を含む）を使えるのは gemini-4-live だけです。',
      voice: 'Gemini Live モードで使う音声です。カスタムの音声名も使えます。',
      thinkingLevel:
        'auto 以外の思考レベル（minimal を含む）を使えるのは gemini-4-live だけです。他のモデルでは auto を使ってください。gemini-4-live では minimal が最も速く応答し、low、medium、high はバックグラウンドで推論します。',
      instructions:
        'ライブ音声のペルソナに追加する文章です（口調、話す速さ、言語など）。Hermes 自身のシステムプロンプトはそのまま残ります。'
    }
  }
}

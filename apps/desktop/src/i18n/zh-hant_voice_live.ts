import type { VoiceLiveCopy } from './types_voice_live'

export const zhHantVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live（全雙工，委派給 Hermes）',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: '在「工具與金鑰」中新增 Gemini API 金鑰即可使用 Gemini Live',
  tapToResume: '點一下繼續',
  tapToResumeHint: '系統已暫停音訊。點一下即可繼續語音對話。',
  interrupt: '打斷',
  speakerBargeIn: '允許揚聲器打斷',
  speakerBargeInHint: '揚聲器播放時，你的聲音可以打斷回覆。在手機上請使用耳機，以免產生回音。',
  insecureContext:
    '即時語音需要安全頁面。請透過 HTTPS 開啟此頁面（例如 Tailscale Serve：https://<device>.<tailnet>.ts.net），或透過 SSH 通道連到 127.0.0.1。',
  noAudioContext: '此瀏覽器無法播放即時音訊（Web Audio 無法使用）。',
  noMediaDevices: '此瀏覽器在此無法存取麥克風。',
  wakePauseFailed: '無法釋放被喚醒詞佔用的麥克風，請再試一次。',
  sessionLost: 'Gemini Live 已在其伺服器端遺失此對話。點一下「重試」即可開始新的對話。',
  geminiKeyReady: '已找到 Gemini 金鑰。Gemini Live 已就緒。',
  geminiKeyMissing:
    '尚未設定 Gemini API 金鑰。Gemini Live 使用 GEMINI_LIVE_API_KEY、GEMINI_API_KEY 或 GOOGLE_API_KEY；不需要 OpenAI 金鑰。',
  addGeminiKey: '新增 Gemini 金鑰',
  geminiEngineUnsupported: '此 Hermes 後端尚未提供 Gemini Live。請更新 Hermes 以使用它。'
}

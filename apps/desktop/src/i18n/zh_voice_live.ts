import type { VoiceLiveCopy } from './types_voice_live'

export const zhVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live（全双工，委托给 Hermes）',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: '在「工具与密钥」中添加 Gemini API 密钥即可使用 Gemini Live',
  tapToResume: '点击继续',
  tapToResumeHint: '系统已暂停音频。点击即可继续语音聊天。',
  interrupt: '打断',
  speakerBargeIn: '允许扬声器打断',
  speakerBargeInHint: '扬声器播放时，你的声音可以打断回复。在手机上请使用耳机，以免产生回声。',
  insecureContext:
    '实时语音需要安全页面。请通过 HTTPS 打开此页面（例如 Tailscale Serve：https://<device>.<tailnet>.ts.net），或通过 SSH 隧道访问 127.0.0.1。',
  noAudioContext: '此浏览器无法播放实时音频（Web Audio 不可用）。',
  noMediaDevices: '此浏览器在此处无法访问麦克风。',
  wakePauseFailed: '无法释放被唤醒词占用的麦克风，请重试。',
  sessionLost: 'Gemini Live 已在其服务端丢失此对话。点击「重试」即可开始新的对话。',
  geminiKeyReady: '已找到 Gemini 密钥。Gemini Live 已就绪。',
  geminiKeyMissing:
    '尚未设置 Gemini API 密钥。Gemini Live 使用 GEMINI_LIVE_API_KEY、GEMINI_API_KEY 或 GOOGLE_API_KEY；无需 OpenAI 密钥。',
  addGeminiKey: '添加 Gemini 密钥',
  geminiEngineUnsupported: '此 Hermes 后端尚未提供 Gemini Live。请更新 Hermes 以使用它。'
}

/** The `settings.fieldLabels.voice` and `settings.fieldDescriptions.voice` overlay. */
export const zhVoiceSettings = {
  fieldLabels: {
    maxRecordingSeconds: '最长录音时长',
    autoTts: '朗读回复',
    voiceChatMode: '语音聊天模式',
    gptLive: {
      voice: 'GPT-Live 音色',
      instructions: 'GPT-Live 人设'
    },
    geminiLive: {
      model: 'Gemini Live 模型',
      voice: 'Gemini Live 音色',
      thinkingLevel: 'Gemini Live 思考强度',
      instructions: 'Gemini Live 人设'
    }
  },
  fieldDescriptions: {
    autoTts: '自动朗读助手回复。',
    voiceChatMode:
      'chained：语音转文字 → Hermes → 文字转语音，使用下方的提供商。gpt-live：一个全双工的 OpenAI 语音模型（gpt-live-1）负责听和说，并把每个实际请求交给 Hermes——由你选择的任意模型带着完整工具集作答。需要 OpenAI API 密钥；语音层按每分钟 $0.05 计费。gemini-live：一个全双工的 Google Gemini Live 模型负责听和说，并以同样的方式把每个实际请求交给 Hermes。无需 OpenAI API 密钥；请在「工具与密钥」中添加 Gemini 密钥。',
    gptLive: {
      voice: 'GPT-Live 模式使用的音色，可填写自定义音色 ID。',
      instructions: '附加到实时语音人设的句子（语气、语速、语言）。Hermes 保留自己的系统提示词。'
    },
    geminiLive: {
      model: 'Gemini Live 模型。可填写自定义模型 ID。只有 gemini-4-live 支持 auto 以外的思考强度（包括 minimal）。',
      voice: 'Gemini Live 模式使用的音色。可填写自定义音色名称。',
      thinkingLevel: '只有 gemini-4-live 支持 auto 以外的思考强度（包括 minimal），其他模型请使用 auto。在 gemini-4-live 上 minimal 响应最快；low、medium 和 high 会在后台推理。',
      instructions: '附加到实时语音人设的句子（语气、语速、语言）。Hermes 保留自己的系统提示词。'
    }
  }
}

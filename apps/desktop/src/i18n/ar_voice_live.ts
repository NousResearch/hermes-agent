import type { VoiceLiveCopy } from './types_voice_live'

export const arVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live (ثنائي الاتجاه الكامل، يفوّض المهام إلى Hermes)',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'أضف مفتاح Gemini API في الأدوات والمفاتيح لاستخدام Gemini Live',
  tapToResume: 'اضغط للاستئناف',
  tapToResumeHint: 'أوقف النظام الصوت مؤقتًا. اضغط لاستئناف المحادثة الصوتية.',
  interrupt: 'مقاطعة',
  speakerBargeIn: 'السماح بالمقاطعة الصوتية من مكبّر الصوت',
  speakerBargeInHint: 'اسمح لصوتك بمقاطعة الردود أثناء تشغيل مكبّر الصوت. استخدم سماعات الرأس على الهاتف لتجنب الصدى.',
  insecureContext:
    'يحتاج الصوت المباشر إلى صفحة آمنة. افتح هذه الصفحة عبر HTTPS (مثل Tailscale Serve: https://<device>.<tailnet>.ts.net) أو عبر نفق SSH إلى 127.0.0.1.',
  noAudioContext: 'لا يستطيع هذا المتصفح تشغيل الصوت المباشر (Web Audio غير متاح).',
  noMediaDevices: 'لا يتيح هذا المتصفح الوصول إلى الميكروفون هنا.',
  wakePauseFailed: 'تعذّر تحرير الميكروفون من كلمة التنبيه. حاول مرة أخرى.',
  sessionLost: 'فقد Gemini Live هذه المحادثة من جهته. اضغط «إعادة المحاولة» لبدء محادثة جديدة.',
  geminiKeyReady: 'تم العثور على مفتاح Gemini. Gemini Live جاهز.',
  geminiKeyMissing:
    'لا يوجد مفتاح Gemini API بعد. يستخدم Gemini Live المتغيرات GEMINI_LIVE_API_KEY أو GEMINI_API_KEY أو GOOGLE_API_KEY، ولا يلزم مفتاح OpenAI.',
  addGeminiKey: 'إضافة مفتاح Gemini',
  geminiEngineUnsupported: 'لا يوفّر خادم Hermes هذا Gemini Live بعد. حدّث Hermes لاستخدامه.'
}

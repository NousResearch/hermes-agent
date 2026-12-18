import type { PreviewUploadTranslations } from './types_preview_uploads'

export const arPreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'تجهيز ملف للرفع…',
  stagePickerTitle: 'اختر الملفات التي يمكن للوكيل رفعها',
  stagedTitle: 'جاهز للرفع',
  stagedMessage: names => `${names} — متاح للوكيل لمدة 10 دقائق. تؤكد كل عملية رفع بنفسك.`,
  stageRefused: names => `لم يُجهَّز (غير قابل للقراءة أو أكبر من 25 ميغابايت): ${names}`,
  consentTitle: 'رفع هذا الملف؟',
  consentBody: (name, size, origin) => `يريد الوكيل إرسال ${name} (${size}) إلى ${origin}.`,
  consentFingerprint: hash => `البصمة ${hash}`,
  consentNote:
    'هذه البايتات بعينها فقط، إلى هذا الموقع فقط، مرة واحدة فقط. أي تغيير في الملف أو موقع مختلف يطلب الإذن مجددًا.',
  upload: 'رفع',
  dontUpload: 'عدم الرفع'
}

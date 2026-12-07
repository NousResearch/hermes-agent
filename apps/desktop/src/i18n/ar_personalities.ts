import type { PersonalitiesTranslations } from './types_personalities'

export const arPersonalities: PersonalitiesTranslations = {
  custom: 'مخصصة…',
  edit: 'تعديل',
  delete: 'حذف',
  createTitle: 'شخصية جديدة',
  editTitle: name => `تعديل ${name}`,
  dialogDescription: 'تُحفظ لدى الوكيل الذي تنطبق عليه هذه الإعدادات. تستخدمها المحادثات الجديدة ما دامت محددة.',
  name: 'الاسم',
  namePlaceholder: 'مثلًا poet',
  nameHint: 'كلمة واحدة: أحرف أو أرقام أو - أو _. بدّل إليها في أي محادثة عبر /personality.',
  description: 'الوصف',
  descriptionPlaceholder: 'ملاحظة قصيرة تظهر في قوائم الشخصيات',
  optional: 'اختياري',
  systemPrompt: 'موجّه النظام',
  systemPromptPlaceholder: 'صف كيف يجب أن يتحدث Hermes ويتصرف.',
  errors: {
    nameRequired: 'أدخل اسمًا.',
    nameInvalid: 'استخدم كلمة واحدة: أحرف أو أرقام أو - أو _.',
    nameTaken: 'توجد شخصية بهذا الاسم بالفعل.',
    promptRequired: 'أدخل موجّه النظام.'
  },
  cancel: 'إلغاء',
  create: 'إنشاء',
  save: 'حفظ',
  deleteTitle: name => `حذف الشخصية ${name}؟`,
  deleteDescription: 'إذا كانت محددة، تعود المحادثات الجديدة إلى عدم استخدام شخصية.',
  deleteUnsupported:
    'لا يستطيع هذا الوكيل حذف الشخصيات من هنا: إصدار Hermes لديه أقدم، أو يدير مدير حزم إعداداته. أزل الإدخال من المكان الذي تُحفظ فيه إعداداته.'
}

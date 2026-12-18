import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const arWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: 'نقل العمل إلى النسخة الرئيسية',
  moveBack: name => `إعادة العمل إلى ${name}`,
  titleToMain: 'نقل العمل إلى النسخة الرئيسية',
  description: (branch, to) =>
    `يسحب ${branch} في ${to} مع تغييراته غير المُودَعة، ثم ينقل هذه المحادثة إلى هناك. ويبقى المجلد الذي تغادره نظيفًا.`,
  thisCommit: 'هذا الإيداع',
  ahead: count => `متقدّم بعدد ${count} من الإيداعات`,
  changes: count => `تنتقل معه تغييرات غير مُودَعة عددها ${count}`,
  noChanges: 'لا توجد تغييرات غير مُودَعة',
  stagedKept: 'تبقى التغييرات المُجهَّزة (staged) مُجهَّزة.',
  ignoredStay: 'تبقى الملفات المتجاهَلة (مثل ‎.env ومخرجات البناء) في مكانها.',
  status: { added: 'جديد', deleted: 'محذوف', modified: 'معدَّل', untracked: 'غير متتبَّع' },
  checking: 'جارٍ فحص النسختين…',
  checkFailed: 'تعذّر فحص النسختين',
  move: 'نقل العمل',
  moving: 'جارٍ النقل…',
  blockDestinationDirty: where =>
    `توجد تغييرات غير مُودَعة في ${where}. أودِعها أو احفظها بـ stash هناك، ثم أعد النقل. لم يتغيّر شيء.`,
  blockOverlap: paths => `تغيّر في الموضعين: ${paths}`,
  blockOperation: (where, operation) => `توجد عملية ${operation} جارية في ${where}. أكملها أو ألغِها أولًا.`,
  blockHandoffRunning:
    'ما زالت نافذة Hermes أخرى تنقل العمل في هذا المستودع. انتظر حتى تنتهي ثم حاول مجددًا. لم يتغير شيء.',
  blockLocked: where => `Git مشغول في ${where} ‏(index.lock). انتظر حتى ينتهي ثم حاول مجددًا.`,
  blockDifferentRepo: 'تنتمي هذه المجلدات إلى مستودعات مختلفة.',
  blockSameCheckout: 'هذه المحادثة تعمل بالفعل في تلك النسخة.',
  blockNoCommit: 'لا تحتوي هذه النسخة على أي إيداع بعد.',
  blockBusyChat: 'ما زالت محادثة تعمل في أحد هذه المجلدات. انتظر حتى تنتهي.',
  movedTitle: 'تم نقل العمل',
  movedBody: (branch, to) => `أصبح ${branch} وتغييراته الآن في ${to}.`,
  unwoundTitle: 'لم يُنقل أي شيء',
  unwoundBody: reason => `فشل النقل وأُعيدت النسختان إلى ما كانتا عليه. ${reason}`,
  unwindFailedTitle: 'توقّف النقل في منتصفه',
  unwindFailedBody: (ref, where) =>
    `عملك محفوظ في ${ref}. لاستعادته في ${where} شغّل: git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: 'أُعيد العمل',
  rebindFailedBody: 'تعذّر على المحادثة تبديل المجلد، لذلك أُعيد العمل إلى مكانه.',
  returnFailedTitle: 'تعذّر إعادة العمل',
  returnFailedBody: (where, reason) =>
    `تعذّر على المحادثة تبديل المجلد، وفشلت إعادة العمل. لا يزال عملك في ${where}. ${reason}`,
  seedToggle: 'جلب التغييرات غير المُودَعة',
  seedHint: 'ينسخ الملفات المحدَّدة إلى شجرة العمل الجديدة. لا تتغيّر هذه النسخة.',
  seedUntrackedHint: 'لا تُنسخ الملفات الجديدة إلا إذا حدّدتها. ولا تُنسخ الملفات المتجاهَلة أبدًا.',
  seedNone: 'لا توجد تغييرات غير مُودَعة في هذه النسخة.',
  seedCount: (selected, total) => `${selected} من ${total} ملفات`,
  seedConflict: 'لا تنطبق التغييرات المحدَّدة على هذا الأساس دون تعارض، لذلك لم تُنشأ شجرة عمل.'
}

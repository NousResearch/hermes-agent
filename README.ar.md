<div lang="ar" dir="rtl">

<p align="center">
  <a href="https://hermesagent.com/"><img src="assets/banner.png" alt="هيرمس (Hermes Agent)" width="100%"></a>
</p>

<h1 align="center" dir="ltr">Hermes Agent ☤</h1>

<p align="center">
  <strong>وكيل ذكاء اصطناعي يطوّر نفسه مع الاستخدام، من <a href="https://nousresearch.com" dir="ltr">Nous Research</a></strong>
</p>

<p align="center">
  <a href="https://hermesagent.com/">hermesagent.com</a> ·
  <a href="https://hermesagent.com/docs/">التوثيق</a> ·
  <a href="https://discord.gg/NousResearch">Discord</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center" dir="ltr">
  <a href="https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627"><img src="assets/app-store-badge.svg" height="40" alt="نزّل هيرمس لأجهزة آيفون من App Store"></a>&nbsp;
  <a href="https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile"><img src="assets/google-play-badge.png" width="134" height="40" alt="نزّل هيرمس لأجهزة أندرويد من Google Play"></a>
</p>

<p align="center" dir="ltr"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ur-pk.md">اردو</a> · <strong lang="ar" dir="rtl">العربية</strong> · <a href="README.de.md" lang="de">Deutsch</a></p>

يتذكّر هيرمس تفضيلاتك، ويبحث في محادثاتك السابقة، ويحوّل طريقة إنجاز المهام المعقّدة إلى مهارات يمكنه استخدامها مجددًا. شغّله على حاسوبك المحمول أو على خادم، ثم تابع المحادثة من هاتفك.

<details>
<summary><strong>ما الذي يستطيع هيرمس فعله؟</strong></summary>

اختر النموذج الذي يناسبك، سواء عبر [Nous Portal](https://portal.nousresearch.com) أو OpenRouter أو OpenAI أو نقطة اتصال خاصة بك أو [أحد المزوّدين الآخرين](https://hermesagent.com/docs/integrations/providers). يمكنك تبديل النموذج بالأمر <code dir="ltr">hermes model</code> من دون تعديل الشيفرة أو الالتزام بمزوّد واحد.

<table dir="rtl">
<tr><td><strong>واجهة تفاعلية في الطرفية</strong></td><td>واجهة نصية متكاملة تتيح تحرير النص على عدة أسطر، والإكمال التلقائي للأوامر التي تبدأ بشرطة مائلة، والرجوع إلى سجل المحادثات، ومقاطعة العمل وتغيير مساره، وعرض مخرجات الأدوات أولًا بأول.</td></tr>
<tr><td><strong>تابع عملك على المنصّة التي تستخدمها</strong></td><td>تعمل منصّات Telegram وDiscord وSlack وWhatsApp وSignal وواجهة سطر الأوامر عبر عملية بوابة واحدة. يمكنك تفريغ الرسائل الصوتية إلى نص ومتابعة المحادثة نفسها عند الانتقال بين المنصّات.</td></tr>
<tr><td><strong>يتعلّم من المهام السابقة</strong></td><td>ينظّم الوكيل ذاكرته بنفسه بمساعدة تذكيرات دورية، وينشئ مهارات تلقائيًا بعد المهام المعقّدة ويحسّنها أثناء الاستخدام. ويبحث بتقنية FTS5 في الجلسات السابقة ويلخّص نتائج البحث بنموذج لغوي ليسترجع ما يحتاجه عبر الجلسات. يبني أيضًا نموذجًا عن المستخدم من خلال الحوار باستخدام <a href="https://github.com/plastic-labs/honcho">Honcho</a>، ويتوافق مع المعيار المفتوح <a href="https://agentskills.io">agentskills.io</a>.</td></tr>
<tr><td><strong>جدولة المهام تلقائيًا</strong></td><td>يتيح مجدول cron المدمج إرسال النتائج إلى أي منصّة. صف باللغة العادية ما تريد، مثل إعداد تقارير يومية أو نسخ احتياطية ليلية أو عمليات تدقيق أسبوعية، وسيجري التنفيذ من دون متابعة منك.</td></tr>
<tr><td><strong>تفويض المهام وتنفيذها بالتوازي</strong></td><td>يمكنك تشغيل وكلاء فرعيين معزولين للعمل على مهام متوازية. في تطبيق سطح المكتب، اتبع المسار <span dir="ltr">Settings → Model → Subagents</span> لاختيار المزوّد والنموذج والحدود، ثم اضغط <span dir="ltr">Apply</span> لتطبيق الإعدادات كاملة. ويمكنك كتابة برامج Python تستدعي الأدوات عبر RPC لتنفّذ عدة خطوات في دور واحد من دون استهلاك سياق النموذج في الخطوات الوسيطة.</td></tr>
<tr><td><strong>يعمل خارج حاسوبك أيضًا</strong></td><td>ستّ بيئات تنفيذ مدمجة للطرفية: التشغيل المحلي، وDocker، وSSH، وModal، وDaytona، وVercel Sandbox، مع دعم بيئات أخرى عبر إضافات مثل <span dir="ltr">Singularity/Apptainer</span>. تحتفظ Daytona وModal بحالة البيئة في تشغيل بلا خوادم تديرها بنفسك؛ تتوقف البيئة عند الخمول وتستأنف العمل عند الحاجة، فتكون التكلفة بين الجلسات شبه معدومة. شغّله على خادم افتراضي خاص بتكلفة 5 دولارات أو على عنقود من وحدات معالجة الرسوميات.</td></tr>
<tr><td><strong>أدوات للبحث</strong></td><td>توليد مسارات التنفيذ على دفعات وضغطها لتدريب الجيل التالي من النماذج القادرة على استدعاء الأدوات.</td></tr>
</table>

</details>

## التثبيت السريع

<table dir="rtl">
<tr>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/desktop#downloads"><img src="assets/install-desktop.svg" width="32" height="32" alt=""><br><strong>هيرمس لسطح المكتب</strong></a>
    <p>استخدم التطبيق على macOS أو Windows أو Linux.</p>
    <a href="https://hermesagent.com/desktop#downloads"><strong>نزّل تطبيق سطح المكتب</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="#hermes-cli"><img src="assets/install-cli.svg" width="32" height="32" alt=""><br><strong>واجهة سطر الأوامر</strong></a>
    <p>اعمل في الطرفية، أو شغّل البرامج النصية، أو اتّصل عبر SSH.</p>
    <a href="#hermes-cli"><strong>ثبّت واجهة سطر الأوامر</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/mobile#download"><img src="assets/install-mobile.svg" width="32" height="32" alt=""><br><strong>هيرمس للهاتف</strong></a>
    <p>تابع المحادثة على هاتفك، سواء كان آيفون أو أندرويد.</p>
    <a href="https://hermesagent.com/mobile#download"><strong>نزّل تطبيق الهاتف</strong></a>
  </td>
</tr>
</table>

<a name="hermes-cli"></a>

### واجهة سطر الأوامر (Hermes CLI)

#### على Linux وmacOS وWSL2

<div dir="ltr">

```bash
curl -fsSL https://hermesagent.com/install.sh | bash
```

</div>

#### على Windows مباشرةً باستخدام PowerShell

> **ملاحظة:** يعمل هيرمس على Windows من دون WSL، بما في ذلك واجهة سطر الأوامر وبوابة المراسلة وواجهة الطرفية والأدوات. وإذا كنت تفضّل WSL2، فاستخدم أمر Linux وmacOS أعلاه. إذا واجهت خللًا، يمكنك [الإبلاغ عنه](https://github.com/NousResearch/hermes-agent/issues).

نفّذ الأمر التالي في PowerShell:

<div dir="ltr">

```powershell
iex (irm https://hermesagent.com/install.ps1)
```

</div>

يستخدم مثبّت الشيفرة المصدرية مدير الحزم PM لتجهيز Python 3.14 وNode.js وnpm وpnpm وripgrep وFFmpeg واعتماديات Python. وإذا لم يجد Git، يضع نسخة موثّقة من Git for Windows في مخزن أدوات هيرمس من دون استبدال نسخة Git في النظام. راجع [طرق التثبيت](https://hermesagent.com/docs/getting-started/installation) لمعرفة طريقة تثبيت حزمة <span dir="ltr">MSIX/App Installer</span> المنفصلة والجهة التي تدير تحديثاتها.

> **أندرويد عبر Termux:** يتوفّر مستودع APT موقّع لأجهزة <code dir="ltr">aarch64</code>، بقناة <code dir="ltr">stable</code> للإصدارات الموسومة وقناة <code dir="ltr">canary</code> للإصدارات التجريبية. تتضمّن الحزمة Python وNode.js وواجهة الطرفية. اتّبع [دليل Termux](https://hermesagent.com/docs/getting-started/termux) بدلًا من استخدام برنامج تثبيت الحاسوب أو الخادم.
>
> **مسارات التثبيت على Windows:** عند التثبيت مباشرةً باستخدام أمر PowerShell أعلاه، يكون المجلد <code dir="ltr">%LOCALAPPDATA%\hermes</code>. أما عند استخدام WSL2 مع أمر Linux، فالمجلد هو <code dir="ltr">~/.hermes</code> كما في Linux.

بعد التثبيت في Bash أو Zsh، أعد تحميل إعدادات الصدفة ثم ابدأ المحادثة:

<div dir="ltr">

```bash
source ~/.bashrc    # or: source ~/.zshrc
hermes
```

</div>

### استكشاف المشكلات وإصلاحها

#### تحذير برنامج مكافحة الفيروسات من الملف <code dir="ltr">uv.exe</code>

قد يعزل Windows Defender أو Bitdefender أو برنامج آخر الملف <code dir="ltr">%LOCALAPPDATA%\hermes\bin\uv.exe</code> على أنه ضار. بالنسبة إلى النسخة المرفقة مع هيرمس، فهذا إنذار خاطئ: الملف هو أداة <code dir="ltr">uv</code> من Astral، وهي مدير حزم Python مكتوب بلغة Rust يستخدمه هيرمس لإدارة بيئة Python. قد تخطئ محركات الكشف المعتمدة على التعلّم الآلي في تصنيف ملفات Rust التنفيذية غير الموقّعة التي تنزّل الحزم وتثبّتها.

**للتحقّق من نسختك:** ثبّت GitHub CLI إن لم يكن مثبّتًا، وسجّل الدخول إلى GitHub، ثم نفّذ أوامر التحقّق التالية في PowerShell:

<div dir="ltr">

```powershell
winget install --id GitHub.cli
gh auth login
$uv = "$env:LOCALAPPDATA\hermes\bin\uv.exe"
$ver = (& $uv --version).Split(' ')[1]
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$zip = "$env:TEMP\uv.zip"
Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$ver/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing
gh attestation verify $zip --repo astral-sh/uv
Expand-Archive $zip "$env:TEMP\uv_x" -Force
(Get-FileHash "$env:TEMP\uv_x\uv.exe").Hash -eq (Get-FileHash $uv).Hash
```

</div>

تتطابق نسختك مع الملف المنشور إذا ظهرت رسالة <span dir="ltr">Verification succeeded</span> وأعاد السطر الأخير القيمة <code dir="ltr">True</code>.

**إذا اخترت إضافة استثناء بعد التحقّق:**

<ul dir="rtl">
  <li><strong dir="ltr">Windows Defender</strong>: افتح PowerShell بصفة مسؤول ونفّذ <code dir="ltr">Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\hermes\bin"</code>.</li>
  <li><strong dir="ltr">Bitdefender</strong>: أضف استثناءً من <span dir="ltr">Protection → Antivirus → Settings → Manage Exceptions</span>.</li>
  <li>أضف <strong>المجلد</strong> إلى الاستثناءات بدلًا من استخدام بصمة الملف؛ فهيرمس يحدّث <code dir="ltr">uv</code> وتتغيّر البصمة مع كل إصدار.</li>
</ul>

للمزيد من التفاصيل، راجع البلاغات في مستودع Astral: [astral-sh/uv#13553](https://github.com/astral-sh/uv/issues/13553)، و[astral-sh/uv#15011](https://github.com/astral-sh/uv/issues/15011)، و[astral-sh/uv#10079](https://github.com/astral-sh/uv/issues/10079).

---

## البدء باستخدام هيرمس

| ما تريد فعله | الأمر |
| --- | --- |
| بدء محادثة في الطرفية | <code dir="ltr">hermes</code> |
| اختيار مزوّد النموذج اللغوي والنموذج | <code dir="ltr">hermes model</code> |
| اختيار الأدوات المفعّلة | <code dir="ltr">hermes tools</code> |
| ضبط قيمة في الإعدادات | <code dir="ltr">hermes config set</code> |
| عرض قيمة من الإعدادات | <code dir="ltr">hermes config get</code> |
| تشغيل بوابة المراسلة، مثل Telegram أو Discord | <code dir="ltr">hermes gateway</code> |
| تشغيل معالج الإعداد الكامل | <code dir="ltr">hermes setup</code> |
| التحديث إلى أحدث إصدار | <code dir="ltr">hermes update</code> |
| تشخيص المشكلات | <code dir="ltr">hermes doctor</code> |

📖 **[التوثيق الكامل](https://hermesagent.com/docs/)**

---

## اشتراك واحد بدلًا من مفاتيح API متعدّدة: Nous Portal

لا يلزمك تغيير مزوّدك المفضّل لاستخدام هيرمس. لكن إذا كنت لا تريد إدارة مفاتيح API منفصلة للنموذج، والبحث على الويب، وتوليد الصور، وتحويل النص إلى كلام، والمتصفّح السحابي، فإن **[Nous Portal](https://portal.nousresearch.com)** يوفّر هذه الخدمات في اشتراك واحد:

<ul dir="rtl">
  <li><strong>أكثر من 300 نموذج:</strong> اختر أيًّا منها باستخدام <code dir="ltr">/model &lt;name&gt;</code>.</li>
  <li><strong>بوابة الأدوات (Tool Gateway):</strong> ابحث على الويب، وولّد الصور عبر FAL، وحوّل النص إلى كلام عبر OpenAI، واستخدم متصفّحًا سحابيًا عبر Browser Use. تمرّ الطلبات عبر اشتراكك من دون الحاجة إلى حسابات إضافية.</li>
</ul>

بعد تثبيت هيرمس، نفّذ الأمر التالي:

<div dir="ltr">

```bash
hermes setup --portal
```

</div>

يسجّل هذا الأمر دخولك عبر OAuth، ويضبط Nous كمزوّد، ويفعّل بوابة الأدوات. لمعرفة الخدمات المتّصلة، شغّل <code dir="ltr">hermes portal info</code> في أي وقت. للتفاصيل، راجع [توثيق بوابة الأدوات](https://hermesagent.com/docs/user-guide/features/tool-gateway).

يمكنك استخدام مفتاحك الخاص لأي أداة في أي وقت، إذ يمكنك اختيار طريقة الاتصال لكل خدمة على حدة.

---

## مرجع سريع: سطر الأوامر ومنصّات المراسلة

لبدء محادثة، شغّل واجهة الطرفية باستخدام <code dir="ltr">hermes</code>، أو شغّل بوابة المراسلة وتواصل مع الوكيل عبر Telegram أو Discord أو Slack أو WhatsApp أو Signal أو البريد الإلكتروني. بعد بدء المحادثة، ستجد أن كثيرًا من الأوامر التي تبدأ بشرطة مائلة تعمل بالطريقة نفسها في الواجهتين.

| الإجراء | سطر الأوامر | منصّات المراسلة |
| --- | --- | --- |
| بدء المحادثة | <code dir="ltr">hermes</code> | شغّل <code dir="ltr">hermes gateway setup</code> ثم <code dir="ltr">hermes gateway start</code> وأرسل رسالة إلى البوت. |
| بدء محادثة جديدة | <code dir="ltr">/new</code> أو <code dir="ltr">/reset</code> | <code dir="ltr">/new</code> أو <code dir="ltr">/reset</code> |
| تغيير النموذج | <code dir="ltr">/model [provider:model]</code> | <code dir="ltr">/model [provider:model]</code> |
| اختيار شخصية للوكيل | <code dir="ltr">/personality [name]</code> | <code dir="ltr">/personality [name]</code> |
| إعادة المحاولة أو التراجع عن الدور الأخير | <code dir="ltr">/retry</code>، <code dir="ltr">/undo</code> | <code dir="ltr">/retry</code>، <code dir="ltr">/undo</code> |
| ضغط السياق أو مراجعة الاستهلاك | <code dir="ltr">/compress</code>، <code dir="ltr">/usage</code>، <code dir="ltr">/insights [--days N]</code> | <code dir="ltr">/compress</code>، <code dir="ltr">/usage</code>، <code dir="ltr">/insights [days]</code> |
| استعراض المهارات | <code dir="ltr">/skills</code> أو <code dir="ltr">/&lt;skill-name&gt;</code> | <code dir="ltr">/&lt;skill-name&gt;</code> |
| مقاطعة العمل الجاري | اضغط <code dir="ltr">Ctrl+C</code> أو أرسل رسالة جديدة. | استخدم <code dir="ltr">/stop</code> أو أرسل رسالة جديدة. |
| حالة المنصّة وإعداداتها | <code dir="ltr">/platforms</code> | <code dir="ltr">/status</code>، <code dir="ltr">/sethome</code> |

للاطّلاع على جميع الأوامر، راجع [دليل سطر الأوامر](https://hermesagent.com/docs/user-guide/cli) و[دليل بوابة المراسلة](https://hermesagent.com/docs/user-guide/messaging).

---

## التوثيق

ستجد التوثيق الكامل على **[hermesagent.com/docs](https://hermesagent.com/docs/)**:

| القسم | المحتوى |
| --- | --- |
| [البدء السريع](https://hermesagent.com/docs/getting-started/quickstart) | ثبّت هيرمس واضبطه وابدأ أول محادثة في دقيقتين. |
| [استخدام سطر الأوامر](https://hermesagent.com/docs/user-guide/cli) | الأوامر واختصارات لوحة المفاتيح والشخصيات والجلسات. |
| [الإعدادات](https://hermesagent.com/docs/user-guide/configuration) | ملف الإعدادات والمزوّدون والنماذج والخيارات المتاحة. |
| [بوابة المراسلة](https://hermesagent.com/docs/user-guide/messaging) | Telegram وDiscord وSlack وWhatsApp وSignal وHome Assistant. |
| [الأمان](https://hermesagent.com/docs/user-guide/security) | الموافقة على الأوامر، وإقران الرسائل الخاصة، والعزل بالحاويات. |
| [الأدوات ومجموعاتها](https://hermesagent.com/docs/user-guide/features/tools) | أكثر من 40 أداة، ومجموعات الأدوات، وبيئات تنفيذ الطرفية. |
| [نظام المهارات](https://hermesagent.com/docs/user-guide/features/skills) | ذاكرة الإجراءات، ومستودع المهارات، وكيفية إنشاء مهارات جديدة. |
| [الذاكرة](https://hermesagent.com/docs/user-guide/features/memory) | الذاكرة الدائمة، والملفات الشخصية للمستخدمين، وأفضل الممارسات. |
| [التكامل مع MCP](https://hermesagent.com/docs/user-guide/features/mcp) | ربط خوادم MCP لإضافة إمكانات جديدة. |
| [الجدولة باستخدام cron](https://hermesagent.com/docs/user-guide/features/cron) | تشغيل المهام في مواعيد محدّدة وإرسال نتائجها عبر المنصّات. |
| [ملفات السياق](https://hermesagent.com/docs/user-guide/features/context-files) | معلومات المشروع وتعليماته التي توجّه كل محادثة. |
| [البنية المعمارية](https://hermesagent.com/docs/developer-guide/architecture) | هيكل المشروع، وحلقة تنفيذ الوكيل، والأصناف الأساسية. |
| [المساهمة](https://hermesagent.com/docs/developer-guide/contributing) | إعداد بيئة التطوير، وتقديم طلبات الدمج، وأسلوب كتابة الشيفرة. |
| [مرجع سطر الأوامر](https://hermesagent.com/docs/reference/cli-commands) | جميع الأوامر وخياراتها. |
| [متغيّرات البيئة](https://hermesagent.com/docs/reference/environment-variables) | مرجع متغيّرات البيئة بالكامل. |

---

## الانتقال من OpenClaw أو وكيل آخر

إذا كنت تستخدم OpenClaw أو Claude Code أو Codex CLI أو Cursor، فيمكن لهيرمس استيراد إعداداتك وذاكرتك ومهاراتك. ويمكنه استيراد مفاتيح API من OpenClaw أيضًا إذا طلبت ذلك.

**أثناء الإعداد:** يسألك <code dir="ltr">hermes setup</code> إن كنت تريد الاستيراد من وكيل آخر، ويحدّد مسبقًا الوكلاء الذين يعثر عليهم. ثم يثبّت الإضافة الرسمية <code dir="ltr">agent-importers</code> ويعرض معاينة قبل الاستيراد.

**في أي وقت بعد التثبيت:** ثبّت الإضافة مرة واحدة لكل ملف شخصي، ثم اختر طريقة الاستيراد المناسبة. استخدم <code dir="ltr">--dry-run</code> للمعاينة دون إجراء تغييرات، أو <code dir="ltr">--migrate-secrets</code> لنقل مفاتيح API المسموح باستيرادها أيضًا.

<div dir="ltr">

```bash
hermes plugins install agent-importers
hermes import-agent openclaw
hermes import-agent openclaw --dry-run
hermes import-agent openclaw --migrate-secrets
hermes import-agent claude-code
```

</div>

لاستيراد البيانات من Codex أو Cursor، استبدل <code dir="ltr">claude-code</code> بـ <code dir="ltr">codex</code> أو <code dir="ltr">cursor</code>.

ما الذي يُستورد من OpenClaw؟

<ul dir="rtl">
  <li><strong>الشخصية:</strong> ملف <code dir="ltr">SOUL.md</code>.</li>
  <li><strong>الذاكرة:</strong> مدخلات الملفين <code dir="ltr">MEMORY.md</code> و<code dir="ltr">USER.md</code>.</li>
  <li><strong>المهارات:</strong> تُنقل المهارات التي أنشأها المستخدم إلى <code dir="ltr">~/.hermes/skills/openclaw-imports/</code>.</li>
  <li><strong>الأوامر المسموح بها:</strong> أنماط الأوامر المعتمدة.</li>
  <li><strong>إعدادات المراسلة:</strong> إعدادات المنصّات والمستخدمون المسموح لهم ودليل العمل.</li>
  <li><strong>مفاتيح API:</strong> المفاتيح المسموح باستيرادها لخدمات مثل Telegram وOpenRouter وOpenAI وAnthropic وElevenLabs، فقط عند استخدام <code dir="ltr">--migrate-secrets</code>.</li>
  <li><strong>ملفات تحويل النص إلى كلام:</strong> ملفات الصوت الموجودة في مساحة العمل.</li>
  <li><strong>تعليمات مساحة العمل:</strong> ملف <code dir="ltr">AGENTS.md</code> عند استخدام <code dir="ltr">--workspace-target</code>.</li>
</ul>

ما زال الأمر القديم <code dir="ltr">hermes claw migrate</code> يعمل. راجع [دليل الانتقال من OpenClaw](https://hermesagent.com/docs/guides/migrate-from-openclaw) و[دليل الاستيراد من وكلاء آخرين](https://hermesagent.com/docs/user-guide/import-from-other-agents).

---

## المساهمة

نرحّب بالمساهمات. يشرح [دليل المساهمة](https://hermesagent.com/docs/developer-guide/contributing) كيفية إعداد بيئة التطوير وأسلوب كتابة الشيفرة وطريقة تقديم طلب دمج.

ابدأ بـ[سير عمل المطوّرين باستخدام مدير الحزم PM](apps/docs/content/en/reference/package-management.md#developer-workflow) لتفعيل البيئة واستخدامها يوميًا وتعديل الاعتماديات والخروج منها. يشرح قسم [إعداد بيئة التطوير](CONTRIBUTING.md#development-setup) كيفية إعداد بيئة الاختبار المنفصلة وأوامر التحقّق.

---

## المجتمع

<ul dir="rtl">
  <li>💬 <a href="https://discord.gg/NousResearch" dir="ltr">Discord</a></li>
  <li>📚 <a href="https://agentskills.io">مستودع المهارات</a></li>
  <li>🐛 <a href="https://github.com/NousResearch/hermes-agent/issues">بلاغات المشكلات</a></li>
  <li>🔌 <a href="https://github.com/avifenesh/computer-use-linux" dir="ltr">computer-use-linux</a>: خادم MCP للتحكّم في سطح مكتب Linux من هيرمس أو من مضيفات MCP أخرى. يدعم أشجار إمكانية الوصول عبر AT-SPI، والإدخال على Wayland وX11، ولقطات الشاشة، واستهداف النوافذ عبر مدير العرض.</li>
  <li>🔌 <a href="https://github.com/AaronWong1999/hermesclaw" dir="ltr">HermesClaw</a>: جسر طوّره المجتمع لتشغيل Hermes Agent وOpenClaw على حساب WeChat نفسه.</li>
</ul>

---

## الترخيص

المشروع مرخّص بموجب MIT. راجع [ملف الترخيص](LICENSE).

**النسخ المتفرّعة وبيانات اعتماد الجهات الخارجية:** يجب على النسخ المتفرّعة مفتوحة المصدر والتوزيعات الأخرى لهيرمس استخدام عميل OAuth خاص بها على Google Cloud، وعدم إعادة استخدام معرّف العميل التابع لـ Nous Research. ولا يحصل عميل النسخة المتفرّعة على إذن استخدام ميزة <span dir="ltr">Connect with Gemini</span> ما لم توافق Google عليه.

من تطوير [Nous Research](https://nousresearch.com).

</div>

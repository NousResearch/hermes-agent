"""Direct asks for a reminder, a wake-up or an alarm in languages other than English.

``approval.smart`` saves a notify-only job without a card only when the user's own message asks for it, and checks
that in code. Its shapes are English with a few phrases of other languages, so "Remind me in 10 minutes to drink
water" was saved at once while the same sentence in German, Spanish, Japanese or Korean got a card.

One row per language, same rule as in English: the clause IS the request from its first word (courtesy and times,
then a command to Hermes) and it says when. Nothing is searched for mid-sentence, so "Mamá me recuerda mañana" and
"엄마가 내일 알려줘요" fail for not having the shape. Words that negate, take back or make conditional are looked up
only in a message one of whose clauses asks in that language, so they never touch another language ("si", "se",
"non"). A sentence after the ask, other than thanks or another ask, may take it back in words no row lists, so it goes
to the card too. To accept a new phrasing, extend the row; to add a language, add a row. Missing one only costs a card.

Arabic is left out: unvowelled "ذكرني" and "أيقظني" are both "remind/wake me" and "he reminded/woke me".
"""
from __future__ import annotations

import re
from typing import NamedTuple

_N = r"\d{1,4}"
_HOUR = r"\d{1,2}(?:[:h]\d\d)?"


class _Language(NamedTuple):
    clause: re.Pattern  # the whole request, matched from the start of a clause
    when: re.Pattern
    refused: re.Pattern  # negation, take-back or condition, anywhere in the message

    def asks(self, clause: str) -> bool:
        return bool(self.clause.match(clause) and self.when.search(clause))


def _command_first(*, when: str, please: str, remind: str, task: str, thing: str, wake: str, refused: str) -> _Language:
    """"[please] [time,] remind me <time | to do it>". After a leading time, *thing* (an article) may follow too.
    *wake* covers "wake me" and "set an alarm", which need no more than a time somewhere in the clause. A comma
    after the command may only lead to courtesy, a time or the task: "wake me at 6, he said" is no request."""
    when = rf"(?<!\w)(?:{when})(?!\w)"
    return _Language(
        re.compile(rf"(?:(?:(?P<time>{when})|(?:{please})(?!\w))[\s,:]*)*+(?:(?:{wake})(?!\w)|(?:{remind})(?!\w)"
                   rf"(?:[\s,]+(?:{please})(?!\w))*+(?=\s*$|[\s,]+(?:{when}|(?:{task})|(?(time)(?:{thing})(?!\w)|(?!)))))"
                   rf"(?:[^,]|,(?=\s*(?:(?:{please})(?!\w)|{when}|{task})))*+$"),
        re.compile(when), re.compile(rf"(?<!\w)(?:{refused})(?!\w)"))


def _command_last(*, when: str, please: str, task: str, command: str, refused: str) -> _Language:
    """"[please] [time] [the task] remind-me", up to the end of the clause."""
    return _Language(re.compile(rf"(?:(?:{when}|{please})[\s,、]*)*+(?:{task})?(?:{command})\s*$"),
                     re.compile(when), re.compile(refused))


_LANGUAGES = (
    _command_first(  # German
        when=(rf"in\s+(?:(?:{_N}|zwei|drei|vier|fünf|zehn)|eine[rmn]?|ein\s+paar|einer\s+halben)\s+(?:minuten?|min|stunden?|tag(?:en)?|wochen?|monat(?:en)?)"
              rf"|(?:um|gegen|ab|auf|für)\s+{_HOUR}(?:\s+uhr)?|{_HOUR}\s+uhr|(?:heute|morgen)(?:\s+(?:früh|morgen|mittag|nachmittag|abend))?|übermorgen"
              r"|(?:(?:jeden|nächsten|diesen|kommenden|am)\s+)?(?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag)(?:s|morgen|abend)?"
              rf"|jeden\s+(?:tag|morgen|mittag|abend)|jede\s+(?:stunde|woche)|alle\s+(?:{_N}|zwei|drei|vier|fünf|zehn)\s+(?:minuten|stunden|tage)|täglich|stündlich|wöchentlich"),
        please=r"bitte|hey|hallo|hi|ok",
        remind=r"erinner[et]?\s+(?:mich|uns)", task=r"(?:daran|dran|an|dass)(?!\w)|(?:\w+\s+){0,6}?(?:zu\s+\w+|\w+zu\w+)n\s*$", thing=r"ans?|de[nr]|die|das|mein\w*",
        wake=(r"weck[et]?\s+mich|wecken\s+sie\s+mich|(?:stell|mach|setz|erstell)e?\s+(?:mir\s+)?(?:bitte\s+)?(?:(?:eine?n?|den|nen)\s+)?(?:wecker|timer|alarm|erinnerung)"),
        refused=r"nicht|kein\w*|nie|nein|nee|vergiss\w*|egal|lass|brauchst|abbrechen|stopp?|falls|wenn|sobald|was|wor(?:an|über|um)|wie|wer|wo"),
    _command_first(  # Spanish
        when=(rf"(?:en|dentro\s+de)\s+(?:(?:{_N}|dos|tres|cuatro|cinco|diez)|una?|unos|media)\s+(?:minutos?|min|horas?|días?|semanas?|mes(?:es)?|rato)"
              rf"|a\s+las?\s+{_HOUR}(?:\s*(?:am|pm|h)|\s+de\s+la\s+(?:mañana|tarde|noche))?|al\s+mediodía|a\s+medianoche|hoy|(?:pasado\s+)?mañana"
              r"|esta\s+(?:mañana|tarde|noche)|(?:(?:todos\s+los|cada|el(?:\s+próximo)?|los|este)\s+)?(?:lunes|martes|miércoles|jueves|viernes|sábados?|domingos?)"
              rf"|todos\s+los\s+días|todas\s+las\s+(?:mañanas|tardes|noches|semanas)|cada\s+(?:(?:{_N}|dos|tres|cuatro|cinco|diez)\s+)?(?:minutos?|horas?|días?|semanas?|mañana|tarde|noche|mes)"),
        please=r"por\s+favor|porfa|hola|oye|ok",
        remind=(r"rec[uo][eé]rda(?:me(?:lo)?|nos)|av[ií]sa(?:me|nos)|(?:me\s+)?(?:puedes|podrías)\s+(?:(?:recordar|avisar)(?:me)?)"),
        task=r"(?:que|de|a)(?!\w)|\w+[aei]r(?:me|lo|la|le|se)?(?!\w)", thing=r"el|las?|los|mis?|una?",
        wake=(r"despi[eé]rt[ae]me|lev[aá]ntame|(?:me\s+)?(?:puedes|podrías)\s+despertar(?:me)?"
              r"|(?:p[oó]n(?:me)?|programa|configura|crea|activa)\s+(?:(?:una?|la|el)\s+)?(?:alarma|temporizador|recordatorio|despertador)"),
        refused=r"no|nunca|olv[ií]d\w*|cancel\w*|d[eé]ja\w*|si|cuando|nada|mejor|qué|cómo|quién|dónde|lo\s+que"),
    _command_first(  # French
        when=(rf"dans\s+(?:(?:{_N}|deux|trois|quatre|cinq|dix)|une?|une\s+demi|quelques)[\s-]*(?:minutes?|min|heures?|h|jours?|semaines?|mois)"
              rf"|(?:à|vers)\s+(?:{_HOUR}(?:\s?h(?:eures?)?)?(?:\s+(?:du\s+(?:matin|soir)|de\s+l'après-midi))?|midi|minuit)|{_HOUR}\s?h(?:eures?)?"
              r"|(?:après-)?demain(?:\s+(?:matin|midi|soir|après-midi))?|aujourd'hui|ce\s+(?:soir|matin|midi)|cet\s+après-midi"
              r"|(?:(?:tous\s+les|chaque|le|ce)\s+)?(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)s?(?:\s+(?:matin|soir|prochain))?"
              rf"|tous\s+les\s+(?:(?:{_N}|deux|trois|quatre|cinq|dix)\s+)?(?:jours|matins|soirs|mois)|toutes\s+les\s+(?:(?:{_N}|deux|trois|quatre|cinq|dix)\s+)?(?:minutes|heures|semaines)|chaque\s+(?:jour|matin|soir|heure|semaine|mois)"),
        please=r"s'il\s+(?:te|vous)\s+pla[iî]t|stp|svp|salut|bonjour|hey|ok",
        remind=(r"rappel(?:le|ez)[- ](?:le[- ])?(?:moi|nous)|pr[eé]v(?:iens|enez)[- ]moi"
                r"|(?:peux[- ]tu|tu\s+peux|pourrais[- ]tu|tu\s+pourrais|pouvez[- ]vous)\s+me\s+(?:rappeler|prévenir)"),
        task=r"d'|(?:de|que|du|pour)(?!\w)|qu'", thing=r"l[ea]s?|m(?:on|a|es)|une?",
        wake=(r"r[eé]veil(?:le|lez)[- ]moi|(?:peux[- ]tu|tu\s+peux|pourrais[- ]tu)\s+me\s+réveiller"
              r"|(?:mets|mettez|règle|programme|crée|lance|ajoute)(?:[- ]moi)?\s+(?:une?|le|la|mon)\s+(?:alarme|r[eé]veil|minuteur|rappel|timer)"),
        refused=r"ne|n'\w+|pas|jamais|non|annul\w*|oubli\w*|laisse|finalement|si|s'(?:il|elle|ils)(?!\s+(?:te|vous)\s+pla)|quand|dès|quoi|ce\s+que|quel\w*|où|comment"),
    _command_first(  # Italian
        when=(rf"[tf]ra\s+(?:(?:{_N}|due|tre|quattro|cinque|dieci)\s+|una?\s+|un'|mezz'|qualche\s+)(?:minut[oi]|min|or[ae]|giorn[oi]|settiman[ae]|mes[ei])"
              rf"|(?:alle|all'|verso\s+le)\s*{_HOUR}(?:\s+(?:di\s+(?:mattina|sera|notte)|del\s+(?:mattino|pomeriggio)))?|a\s+mezzogiorno|a\s+mezzanotte"
              r"|(?:dopo)?domani(?:\s+(?:mattina|pomeriggio|sera))?|oggi|stasera|stamattina|stanotte"
              r"|(?:(?:ogni|il|tutti\s+i)\s+)?(?:lunedì|martedì|mercoledì|giovedì|venerdì|sabato|domenica)(?:\s+(?:mattina|sera|prossimo))?"
              rf"|ogni\s+(?:(?:{_N}|due|tre|quattro|cinque|dieci)\s+)?(?:minuti|or[ae]|giorn[oi]|mattina|sera|settimana|mese)|tutti\s+i\s+giorni"),
        please=r"per\s+favore|per\s+piacere|ciao|ehi|ok",
        remind=r"ricorda(?:mi|ci|melo)|avvisa(?:mi|ci)|(?:mi\s+)?(?:puoi|potresti)\s+(?:ricordar|avvisar)(?:e|mi)",
        task=r"d'|(?:di|che|del(?:la)?)(?!\w)", thing=r"il|l[aeo]|l'\w+|i|gli|una?|mi[oa]",
        wake=(r"svegliami|(?:mi\s+)?(?:puoi|potresti)\s+svegliar(?:e|mi)"
              r"|(?:imposta|metti(?:mi)?|crea|programma|attiva|punta)\s+(?:(?:una?|la|il)\s+)?(?:sveglia|timer|allarme|promemoria)"),
        refused=r"non|no|mai|annull\w*|lascia|dimentic\w*|niente|anzi|se|quando|appena|cosa|quello\s+che|chi|come|dove"),
    _command_first(  # Portuguese
        when=(rf"(?:em|daqui\s+a|dentro\s+de)\s+(?:(?:{_N}|duas|dois|três|quatro|cinco|dez)|uma?|meia|alguns)\s+(?:minutos?|min|horas?|dias?|semanas?|m[eê]s(?:es)?)"
              rf"|[àa]s?\s+{_HOUR}(?:\s*h(?:oras)?)?(?:\s+da\s+(?:manhã|tarde|noite))?|(?:ao\s+)?meio-dia|(?:à\s+)?meia-noite"
              r"|(?:depois\s+de\s+)?amanhã(?:\s+(?:cedo|de\s+manhã|à\s+(?:tarde|noite)))?|hoje(?:\s+à\s+(?:tarde|noite))?"
              r"|(?:(?:toda|todas\s+as|todo|todos\s+os|na|no|cada|próxima)\s+)?(?:segunda|terça|quarta|quinta|sexta)s?(?:-feiras?)?"
              r"|(?:(?:todo|todos\s+os|no|cada)\s+)?(?:sábado|domingo)s?"
              rf"|(?:a\s+)?cada\s+(?:(?:{_N}|duas|dois|três|quatro|cinco|dez)\s+)?(?:minutos?|horas?|dias?|semanas?)|todos?\s+(?:os\s+)?dias?|toda\s+(?:manhã|tarde|noite|semana)"),
        please=r"por\s+favor|oi|olá|ei|ok",
        remind=(r"me\s+(?:lembr[ea]|avis[ea])|(?:lembr[ea]|avis[ea])-me"
                r"|(?:você\s+)?(?:pode|podes|poderia)\s+(?:me\s+(?:lembrar|avisar)|(?:lembrar|avisar)-me)"),
        task=r"(?:d[eoa]|que|pra|para)(?!\w)", thing=r"[oa]s?|uma?|meu|minha",
        wake=(r"me\s+acorde|acord[ea]-me|(?:você\s+)?(?:pode|podes|poderia)\s+(?:me\s+acordar|acordar-me)"
              r"|(?:coloque|coloca|põe|ponha|crie|cria|defina|define|programe|programa|ative|ativa|configure|configura)"
              r"\s+(?:(?:uma?|o)\s+)?(?:alarme|despertador|timer|temporizador|lembrete)"),
        refused=r"não|nunca|nem|cancel\w*|esque[cç]\w*|deix[ae]\w*|se|quando|assim\s+que|desist\w*|[do]?o\s+que|quem|como|onde"),
    _command_first(  # Russian
        when=(rf"через\s+(?:(?:(?:{_N}|два|две|три|четыре|пять|десять)|пару|полтора|несколько)\s+)?(?:минут[ыу]?|мин|час(?:а|ов)?|полчаса|день|дн(?:я|ей)|недел[юиь]|месяц)"
              rf"|(?:в|к|около|на)\s+{_HOUR}(?:\s+(?:час(?:а|ов)?(?:\s+(?:утра|дня|вечера))?|утра|дня|вечера|ночи))?|в\s+(?:полдень|полночь)"
              r"|(?:после)?завтра(?:\s+(?:утром|днём|днем|вечером))?|сегодня(?:\s+(?:днём|днем|вечером|ночью))?"
              r"|(?:в|во|кажд(?:ый|ую|ое)|по)\s+(?:понедельник(?:ам)?|вторник(?:ам)?|сред[уы]|средам|четверг(?:ам)?|пятниц(?:у|ам)|суббот(?:у|ам)|воскресенье|воскресеньям)"
              rf"|кажд(?:ый|ую|ое|ые)\s+(?:(?:{_N}|два|две|три|четыре|пять|десять)\s+)?(?:день|час|утро|вечер|неделю|месяц|минут|час(?:а|ов))|ежедневно"),
        please=r"пожалуйста|плиз|привет|эй|ок|мне",
        remind=r"(?:напомни|напоминай)(?:те)?(?:\s+(?:мне|нам))?|(?:можешь|можете|сможешь)\s+(?:мне\s+)?напомнить(?:\s+мне)?",
        task=r"(?:об?|про|что|чтобы)(?!\w)|\w+(?:ть|ти|чь)(?:ся)?(?!\w)", thing=r"мо[йюи]|моё",
        wake=(r"разбуди(?:те)?(?:\s+меня)?|(?:можешь|можете)\s+разбудить(?:\s+меня)?"
              r"|(?:поставь|поставьте|заведи|установи|включи|создай|сделай)\s+(?:мне\s+)?(?:будильник|таймер|напоминание)"),
        refused=r"не|нет|ни|отмен\w*|забудь\w*|забей|передумал\w*|неважно|ладно|если|когда|как\s+только|(?:что|чего|ч[её]м)\s+(?:мы|я|ты|он|она|они)|как|кто|где"),
    _command_first(  # Ukrainian
        when=(rf"(?:через|за)\s+(?:(?:(?:{_N}|два|дві|три|чотири|п'ять|десять)|пару|півтори|кілька)\s+)?(?:хвилин[иу]?|хв|годин[иу]?|півгодини|день|дн(?:і|ів)|тиждень|тижні|місяць)"
              rf"|(?:об?|на)\s+{_HOUR}(?:\s+(?:годин[іу]|ранку|дня|вечора|ночі))*|(?:після)?завтра(?:\s+(?:вранці|зранку|вдень|ввечері|увечері))?"
              r"|сьогодні(?:\s+(?:вдень|ввечері|увечері|вночі))?|що(?:дня|ранку|вечора|години|тижня|понеділка|вівторка|середи|четверга|п'ятниці|суботи|неділі)"
              r"|(?:в|у|кожн(?:ий|у|ої)|по)\s+(?:понеділ(?:ок|ка|ках)|вівтор(?:ок|ка)|серед[уи]|четвер(?:га)?|п'ятниц[юі]|субот[уи]|неділ[юі])"
              rf"|кожн(?:ий|у|і|ої)\s+(?:(?:{_N}|два|дві|три|чотири|п'ять|десять)\s+)?(?:день|годин[уи]|ранок|вечір|тиждень|хвилин)"),
        please=r"будь\s+ласка|привіт|гей|ок|мені",
        remind=r"нагад(?:ай|уй)(?:те)?(?:\s+(?:мені|нам))?|(?:можеш|можете|зможеш)\s+(?:мені\s+)?нагадати(?:\s+мені)?",
        task=r"(?:про|що|щоб)(?!\w)|\w+ти(?:ся)?(?!\w)", thing=r"мо[йюї]|моє",
        wake=(r"(?:роз|з)буд(?:и|іть)(?:\s+мене)?|(?:постав|встанови|заведи|увімкни|створи|зроби)\s+(?:мені\s+)?(?:будильник|таймер|нагадування)"),
        refused=r"не|ні|скасу\w*|відмін\w*|забудь\w*|забий|передума\w*|неважливо|якщо|коли|щойно|(?:що|чого|чому)\s+(?:ми|я|ти|він|вона|вони)|як|хто|де"),
    _command_first(  # Hungarian
        when=(rf"(?:{_N}|egy|két|fél|másfél|pár)\s*(?:perc|óra|nap|hét|hónap)\s+múlva"
              rf"|(?:(?:reggel|délelőtt|délután|este)\s+)?(?:{_HOUR}(?:-?kor|\s+óra(?:kor)?|\s+órára|-r[ae])|délben|éjfélkor)"
              r"|holnap(?:után)?(?:\s+(?:reggel|délelőtt|délután|este))?|ma(?:\s+(?:délután|este|éjjel))?"
              r"|(?:minden\s+)?(?:hétfőn|kedden|szerdán|csütörtökön|pénteken|szombaton|vasárnap)(?:\s+(?:reggel|este))?"
              rf"|minden\s+(?:nap|reggel|este|órában|héten)|(?:naponta|óránként|hetente)|{_N}\s+(?:percenként|óránként)"),
        please=r"kérlek|légyszi|légy\s+szíves|szia|hé|ok",
        remind=r"emlékeztess(?:en)?|szólj(?:on)?|(?:tudnál|tudsz)\s+(?:emlékeztetni|szólni)", task=r"(?:hogy|arra)(?!\w)", thing=r"az?",
        wake=(r"ébressz(?:en)?(?:\s+fel)?|kelts(?:en)?(?:\s+fel)?"
              r"|(?:állíts|állítson|csinálj|tegyél|indíts)(?:\s+be)?(?:\s+nekem)?\s+(?:egy\s+)?(?:ébresztőt|időzítőt|emlékeztetőt|riasztást)"),
        refused=r"ne|nem|mégse\w*|hagyd|töröl\w*|hagyjuk|felejts\w*|mindegy|sose\w*|ha|amikor|amint|mi(?:t|ről|kor|ért)?|hogyan|hol|ki"),
    _command_last(  # Turkish
        when=(rf"(?<!\w)(?:(?:(?:{_N}|iki|üç|dört|beş|on)|bir|iki|üç|yarım|birkaç)\s+(?:dakika|dk|saat|gün|hafta|ay)\s+(?:sonra|içinde)"
              r"|(?:saat\s+)?\d{1,2}(?:[:.]\d\d)?'?(?:d[ae]|t[ae]|y?[ae])|(?:yarın|bugün|öbür\s+gün)(?:\s+(?:sabah|öğlen|akşam))?|bu\s+(?:sabah|akşam|gece)"
              r"|(?:her\s+)?(?:pazartesi|salı|çarşamba|perşembe|cuma|cumartesi|pazar)(?:\s+(?:günü|sabahı|akşamı))?"
              rf"|her\s+(?:gün|sabah|akşam|gece|saat|hafta|(?:{_N}|iki|üç|dört|beş|on)\s+(?:dakikada|saatte|günde)(?:\s+bir)?))(?!\w)"),
        please=r"(?:lütfen|hey|selam|merhaba|bana|beni|ok|sabah|akşam|öğleden\s+sonra|saat)(?!\w)",
        # "Ali'ye", "eşime" and "annemin almasını" are about somebody else, "gelince" and "yağarsa" are conditions.
        task=r"(?:(?![^\W\d]+'y?[ae](?!\w))(?!\w*(?:[aeıiuü]m[ae]|y?s[ae][mnk]|[mn][ae]s[ıi]n[ıi]|l[ae]r[ıi]n[ıi]|[ıiuü]nc[ae]|[aeıiuü]?rs[ae]|d[ıiuü]ğ[ıiuü]nd[ae])(?!\w))[\w'-]{1,25}\s+){0,8}?",
        command=(r"(?:hatırlat(?:ır\s+mısın|abilir\s+misin|sana|ın)?|uyandır(?:ır\s+mısın|abilir\s+misin|sana)?|haber\s+ver(?:ir\s+misin|sene)?"
                 r"|(?:alarm|zamanlayıcı|hatırlatıcı|hatırlatma)\s+(?:kur|ayarla|koy|ekle|oluştur)(?:[ae]?r\s+m[ıiuü]s[ıiuü]n|abilir\s+misin|sana)?)(?:\s+lütfen)?"),
        refused=r"(?<!\w)(?:değil|iptal\w*|vazgeç\w*|boş\s?ver\w*|gerek\s+yok|gerekmez|gerek\s+kalmadı|unut|hayır|yok|eğer|ne|neyi|nasıl|kim|nerede)(?!\w)"),
    _command_last(  # Korean; the task is an order to oneself ("물 마시라고")
        when=(r"(?<!\S)(?:(?:오늘|내일|모레|매일|매주|평일|주말)(?:마다|에)?|[월화수목금토일]요일(?:마다|에)?"
              r"|(?:\d{1,2}\s?시(?:\s?(?:\d{1,2}\s?분|반))?|\d{1,2}:\d\d|정오|자정)(?:에|마다)?"
              rf"|(?:{_N}|한|두|세|네|다섯|열)\s?(?:분|시간|일|주)\s?(?:(?:뒤|후)에?|있다가?|마다))(?![가-힣])"),
        please=r"(?:(?:새벽|아침|점심|오전|오후|저녁|밤)(?:에|마다)?|오늘\s?밤|나한테|저한테)(?!\S)",
        # A word that hands it to somebody, names a subject or sets a condition breaks the shape.
        task=(r"(?:(?!\S{0,20}(?:한테|에게|께|더러|이|가|은|는|면|때|땐|시|[나치우끄내하]고)(?!\S))[\w.%/~-]{1,20}\s){0,8}?"
              r"(?!\S{0,20}(?:이|거|휴가)라고)\w{1,20}라고\s?"),
        command=(r"(?:(?:좀|꼭|다시)\s)?(?:알려|깨워|리마인드\s?해|(?:알람|알림|타이머|리마인더)(?:을|를)?\s?(?:맞춰|설정해))"
                 r"\s?(?:줘요?|주세요|줄래요?|줄\s?수\s?있(?:어요?|나요?))"),
        refused=r"지\s?마(?:세요|요|라)?(?![가-힣])|지\s?말|됐어|됐다|아냐|아니[다야]|(?<!\S)아니(?!\S)|그만|말고|대신|안\s?해도|필요\s?없|취소|무슨|(?<!\S)(?:뭐|뭘|왜|누가|어디)"),
    _command_last(  # Japanese; "教えて" and "知らせて" also ask for facts, so they need "…ように" or nothing before them
        when=(rf"(?:(?:{_N}|一|半)(?:分|時間|日|週間|[かヶカケ]月)(?:後|おき|ごと)|\d{{1,2}}時(?:半|\d{{1,2}}分)?|\d{{1,2}}:\d\d"
              r"|明日|あした|明後日|あさって|今日|今夜|今晩|明朝|来週|毎(?:日|朝|晩|週|月|時間?)|[月火水木金土日]曜日?)(?:[にの]|ごろに?|頃に?)?"),
        please=r"(?:ねえ|すみません|悪いけど|お願い|午前|午後|朝|昼|夕方|夜)の?",
        task=r"[^\s、,。が]{1,30}?(?:ように?|って)、?",
        command=(r"(?:(?:[^\s、,。がに]{1,20}?[をの])?(?:リマインド|通知)(?:を)?し?て?|(?:教え|知らせ|声(?:を)?かけ|思い出させ|起こし)て"
                 r"|(?:アラーム|タイマー|目覚まし|リマインダー)を?(?:\d{1,2}時半?に|\d{1,2}:\d\dに)?(?:かけ|セットし|設定し|作っ|入れ|登録し)て)"
                 r"(?:ください|下さい|ほしい|欲しい|くれる|くれない|くれますか|もらえる|もらえますか|ね|お願い(?:します)?)?"),
        refused=r"ないで|なくて(?:いい|大丈夫)|やっぱ|やめ|キャンセル|取り消|いらない|不要|結構|もし|たら|れば|何|誰|どこ"),
    _Language(  # Chinese, both scripts
        re.compile(r"(?:(?:请|請|麻烦你?|麻煩你?|你?(?:能不能|可不可以|能|可以)|帮我|幫我|记得|記得|在|到|{when})[\s,的]*)*+"
                   r"(?:(?:提醒|叫醒|通知|喊)我(?!们|們|的?(?:老婆|太太|老公|先生|[妈媽爸哥姐弟妹]|[儿兒]子|女[儿兒]|孩子|小孩|同事|朋友|家人))|叫我(?:起床|起来|起來|一下|(?=\s*$))"
                   r"|(?:设置|設置|设定|設定|设|設|定|订|訂|调|調)(?:一?[个個])?(?:{when}[\s的]*)*(?:闹钟|鬧鐘|闹铃|鬧鈴|计时器|計時器|提醒))(?![了过過])[^,]*$"
                   .replace("{when}", when_zh := (
                       r"(?:(?:早上|上午|中午|下午|傍晚|晚上|凌晨)?(?:\d{1,2}:\d\d|[\d一二两兩三四五六七八九十]{1,3}\s?[点點](?:半|整|钟|鐘|[\d一二三四五]{1,3}分?)?)"
                       r"|(?:[\d一二两兩三四五六七八九十]{1,4}|半|几|幾)\s?[个個]?半?(?:小时|小時|钟头|鐘頭|分钟|分鐘|天|周|週|星期|月)[之以]?[后後]"
                       r"|今天|今晚|明天|明早|明晚|[后後]天|每(?:天|晚|早|[个個]?(?:小时|小時|月|星期)|隔?\s?[\d一两兩二三四五六十半]{1,3}\s?[个個]?(?:小时|小時|分钟|分鐘|天))"
                       r"|(?:每|下|这|這|本)?[个個]?(?:周|週|星期|礼拜|禮拜)[一二三四五六日天])"))),
        re.compile(when_zh), re.compile(r"不要|不用|不必|不需要|别|別|没|沒|算了|取消|免了|如果|要是|的话|的話|的時候|的时候|什么|什麼|怎么|怎麼|[谁誰]")),
)


def asks(clause: str) -> bool:
    """*clause* is a direct request to Hermes, in one of these languages, for a notice at a time."""
    return any(language.asks(clause) for language in _LANGUAGES)


# What may follow an ask in its message without changing it. Possessive: a run of symbols must not backtrack.
_THANKS = re.compile(
    r"\W*+(?:(?:(?:vielen\s+|besten\s+)?dank(?:e(?:\s+(?:dir|schön|sehr))?)?|(?:muchas\s+)?gracias|merci(?:\s+(?:beaucoup|bien|d'avance))?"
    r"|grazie(?:\s+(?:mille|tante))?|(?:muito\s+)?obrigad[oa]|valeu|(?:большое\s+)?спасибо(?:\s+большое)?|(?:дуже\s+)?дякую"
    r"|kösz(?:i|önöm)(?:\s+szépen)?|(?:çok\s+)?(?:teşekkür(?:ler|\s+ederim)|sağ\s?ol)|고마워요?|고맙습니다|감사(?:합니다|해요)|땡큐|부탁(?:해요?|드려요|드립니다)"
    r"|(?:どうも)?ありがとう(?:ございます)?|よろしく(?:お願いします|ね)?|お願い(?:します)?|(?:谢谢|謝謝|多谢|多謝|感谢|感謝|拜托|拜託|麻烦|麻煩)(?:你|您|啦|了)?"
    r"|bitte(?:\s+schön)?|por\s+favor|s'il\s+(?:te|vous)\s+pla[iî]t|stp|svp|per\s+favore|пожалуйста|будь\s+ласка|kérlek|lütfen|thanks?(?:\s+you)?|thx)\W*+)*+")


def refused(message: str, clauses: list[str]) -> bool:
    """*message* asks in one of these languages and also negates, takes back or hedges in it. No list of take-backs
    is complete ("Schon gut", "됐네", "もういいよ"), so any later sentence but thanks or another ask counts as one."""
    first = next((i for i, clause in enumerate(clauses) if asks(clause)), None)
    if first is None:
        return False
    return (any(not asks(clause) and not _THANKS.fullmatch(clause) for clause in clauses[first + 1:])
            or any(language.refused.search(message) and any(map(language.asks, clauses)) for language in _LANGUAGES))

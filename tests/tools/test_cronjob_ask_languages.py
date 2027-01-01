"""A direct ask for a reminder counts in every language of ``approval.ask_languages``, and what only looks like
one goes to the card: a statement, a question, somebody else's reminder, reported speech, a negation, a take-back, a condition."""

import pytest

from approval.smart import _could_approve, _quoted_request

_ASKS = {
    "de": ("Erinnere mich in 10 Minuten daran, Wasser zu trinken", "Weck mich in einer Stunde",
           "Jeden Montag um 9 erinnere mich an den Bericht", "Stell einen Wecker auf 7"),
    "es": ("Recuérdame en 10 minutos beber agua", "Despiértame en una hora",
           "Todos los lunes a las 9 recuérdame enviar el informe", "Pon una alarma a las 7"),
    "fr": ("Rappelle-moi dans 10 minutes de boire de l'eau", "Réveille-moi dans une heure",
           "Tous les lundis à 9h rappelle-moi d'envoyer le rapport", "Mets une alarme à 7h, s'il te plaît"),
    "it": ("Ricordami tra 10 minuti di bere acqua", "Svegliami tra un'ora",
           "Ogni lunedì alle 9 ricordami di mandare il report", "Metti una sveglia alle 7"),
    "pt": ("Me lembre em 10 minutos de beber água", "Me acorde em uma hora",
           "Toda segunda às 9 me lembra de mandar o relatório", "Coloca um alarme para as 7"),
    "ru": ("Напомни мне через 10 минут выпить воды", "Разбуди меня через час",
           "Каждый понедельник в 9 напоминай отправить отчёт", "Поставь будильник на 7"),
    "uk": ("Нагадай мені через 10 хвилин випити води", "Розбуди мене за годину",
           "Щопонеділка о 9 нагадуй надіслати звіт", "Постав будильник на 7"),
    "hu": ("Emlékeztess 10 perc múlva, hogy igyak vizet", "Ébressz fel egy óra múlva",
           "Minden hétfőn 9-kor szólj, hogy küldjem el a jelentést", "Állíts be ébresztőt 7-re"),
    "tr": ("10 dakika sonra su içmemi hatırlat", "Beni bir saat sonra uyandır",
           "Her pazartesi 9'da raporu göndermemi hatırlat", "Saat 7'ye alarm kur"),
    "ko": ("10분 뒤에 물 마시라고 알려줘", "한 시간 뒤에 깨워줘", "매주 월요일 9시에 보고서 쓰라고 알려줘", "7시에 알람 맞춰줘", "9시에 알려줘"),
    "ja": ("10分後に水を飲むようにリマインドして", "1時間後に起こして", "毎週月曜9時に週報を出すよう教えて", "7時にアラームをセットして"),
    "zh": ("10分钟后提醒我喝水", "一个小时后叫醒我", "每周一9点提醒我发周报", "帮我定个7点的闹钟"),
    "zh-hant": ("10分鐘後提醒我喝水", "一個小時後叫我起床", "每週一9點提醒我寄週報", "幫我設一個7點的鬧鐘"),
}
_NOT_ASKS = {
    "de": ("Mama erinnert mich morgen an den Termin", "Erinnere mich morgen bitte nicht", "Weck mich um 6. Ach nee, lass mal",
           "Erinnere mich, worüber wir heute gesprochen haben", "Erinnere mich um 9 an den Schirm, falls es regnet", "Weck mich um 6, sagte er und legte auf"),
    "es": ("Mi mamá me recuerda mañana lo de la cita", "Pon una alarma a las 7. Mejor cancélala", "Recuérdame de qué hablamos hoy",
           "Recuérdale a Juan mañana lo del partido", "Recuérdame a las 9 llevar el paraguas si llueve", "Despiértame a las 6, dijo él, y colgó"),
    "fr": ("Maman me rappelle demain", "Mets une alarme à 7h. En fait annule", "Rappelle-moi de quoi on a parlé aujourd'hui",
           "Rappelle à Paul demain qu'il a entraînement", "Rappelle-moi à 9h de prendre un parapluie s'il pleut", "Réveille-moi à 6h, a-t-il dit"),
    "it": ("La mamma domani mi ricorda l'appuntamento", "Svegliami alle 6. Anzi, lascia stare", "Ricordami di cosa abbiamo parlato oggi",
           "Ricorda a Marco domani l'allenamento", "Ricordami alle 9 di prendere l'ombrello se piove", "Svegliami alle 6, ha detto lui"),
    "pt": ("Minha mãe me lembra amanhã", "Me acorde às 6. Ah, deixa pra lá", "Me lembra do que a gente conversou hoje",
           "Lembra o João amanhã do treino", "Me lembra às 9 de levar o guarda-chuva se chover"),
    "ru": ("Мама завтра напомнит мне о записи", "Поставь будильник на 7. Хотя отмени", "Напомни, о чём мы сегодня говорили",
           "Напомни Саше завтра про тренировку", "Напомни в 9 взять зонт, если пойдёт дождь", "Разбуди в 6, сказал он"),
    "uk": ("Мама завтра нагадає мені про запис", "Постав будильник на 7. Хоча скасуй", "Нагадай, про що ми сьогодні говорили",
           "Нагадай Сашкові завтра про тренування", "Нагадай о 9 взяти парасольку, якщо піде дощ", "Розбуди о 6, сказав він"),
    "hu": ("Anya holnap emlékeztet majd", "Ébressz fel 6-kor. Á, inkább hagyd", "Emlékeztess, miről beszéltünk ma",
           "Emlékeztesd Pétert holnap az edzésre", "Emlékeztess 9-kor az esernyőre, ha esik", "Ébressz 6-kor, mondta"),
    "tr": ("Annem yarın bana hatırlatacak", "Beni 6'da uyandır. Yok, boşver", "Bugün ne konuştuğumuzu hatırlat",
           "Yarın Ali'ye antrenmanı hatırlat", "Yağmur yağarsa 9'da şemsiyeyi hatırlat", "Eşime 9'da toplantıyı hatırlat"),
    "ko": ("엄마가 내일 알려줘요", "내일 날씨 알려줘", "10분 뒤에 알려주지 마", "7시에 알람 맞춰줘. 아냐 취소", "10분 뒤에 엄마한테 약 먹으라고 알려줘",
           "비가 오면 9시에 알려줘", "3시에 무슨 회의 있는지 알려줘", "내일 휴가라고 알려줘"),
    "ja": ("母が明日リマインドしてくれる", "明日の天気を教えて", "明日はリマインドしないで", "6時に起こして。やっぱりいいや", "今日何を話したか思い出させて",
           "雨が降ったら9時に教えて"),
    "zh": ("妈妈明天会提醒我", "明天别提醒我了", "定个7点的闹钟。还是取消吧", "提醒我一下我们今天聊了什么", "明天10点提醒小王去训练", "如果下雨，9点提醒我带伞"),
    "zh-hant": ("媽媽明天會提醒我", "明天不要提醒我", "設個7點的鬧鐘。還是取消好了", "提醒我一下我們今天聊了什麼", "明天10點提醒小明去練習",
                "如果下雨，9點提醒我帶傘"),
}


@pytest.mark.parametrize("language", _ASKS)
def test_a_direct_ask_counts_in_every_language(language):
    assert [m for m in _ASKS[language] if not (_could_approve(m) and _quoted_request(f'APPROVE "{m}"', m))] == []


@pytest.mark.parametrize("language", _NOT_ASKS)
def test_what_only_looks_like_an_ask_goes_to_the_card(language):
    """Whichever fragment of it the review quotes."""
    def passes(message):
        words = message.split()
        quotes = {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1)}
        return _could_approve(message) or any(_quoted_request(f'APPROVE "{q}"', message) for q in quotes)
    assert [m for m in _NOT_ASKS[language] if passes(m)] == []


@pytest.mark.parametrize("message", ["Remind me at 9 to buy non-fat milk", "Remind me tomorrow to email Se Ri"])
def test_another_languages_no_or_if_does_not_touch_an_english_ask(message):
    assert _could_approve(message)


_TAKE_BACKS = {  # in words the rows do not list
    "de": "Schon gut", "es": "Da igual", "fr": "Tant pis", "it": "Va bene così", "pt": "Tanto faz", "ru": "Отбой", "uk": "Облиш",
    "hu": "Jól van így", "tr": "Neyse", "ja": "もういいよ", "zh": "撤回", "zh-hant": "撤回",
    "ko": ("됐습니다", "됐네", "아니에요", "아닙니다", "안 알려줘도 돼", "괜찮아", "괜찮아요", "잊어버려"),
}
_THANKS = {
    "de": "Danke dir!", "es": "¡Gracias!", "fr": "Merci d'avance", "it": "Grazie mille", "pt": "Obrigada", "ru": "Спасибо", "uk": "Дякую",
    "hu": "Köszönöm", "tr": "Teşekkürler", "ko": "고마워 🙏", "ja": "よろしくお願いします", "zh": "谢谢", "zh-hant": "謝謝",
}


@pytest.mark.parametrize("language", _ASKS)
def test_a_later_sentence_takes_the_ask_back_unless_it_is_thanks_or_another_ask(language):
    ask, other = _ASKS[language][:2]
    take_backs = _TAKE_BACKS[language] if language == "ko" else (_TAKE_BACKS[language],)
    assert [t for t in take_backs if _could_approve(f"{ask}. {t}") or _quoted_request(f'APPROVE "{ask}"', f"{ask}. {t}")] == []
    assert _could_approve(f"{ask}. {_THANKS[language]}") and _could_approve(f"{ask}. {other}.")

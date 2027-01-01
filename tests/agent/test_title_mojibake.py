import pytest

from agent.title_generator import _clean_title, _repair_mojibake, auto_title_session, generate_title
from tests.fakes.fake_llm_provider import Text
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def test_utf8_read_as_cp1250_is_restored():
    assert _clean_title("Salutation amicale \u0102\u00a0 Hugo") == "Salutation amicale à Hugo"


def test_utf8_read_as_cp1252_is_restored():
    assert _repair_mojibake("Pr\u00c3\u00a9parer la r\u00c3\u00a9union") == "Préparer la réunion"


def test_clean_text_is_untouched():
    for title in ("Préparer la réunion", "Mail à Paul", "Ça coûte 10 €", "Plain ASCII title", "日本語のタイトル"):
        assert _repair_mojibake(title) == title


@pytest.mark.parametrize(("source", "model_output", "expected"), [
    # #174582: UTF-8 read as iso8859-16 (``è`` = C3 A8 -> ``Ăš``). cp1250 also round-trips ``Ăš``,
    # as ``Ú``; the typed guard rejects that candidate and iso8859-16 restores the title.
    ("diagnostiquer accès serveur de mise à jour",
     "Diagnostiquer accĂšs serveur de mise Ă\u00a0 jour",
     "Diagnostiquer accès serveur de mise à jour"),
    ("concevoir système lumières connectées home assistant",
     "Concevoir systĂšme lumiĂšres connectĂ©es Home Assistant",
     "Concevoir système lumières connectées Home Assistant"),
    # #174582: UTF-8 read as cp874 (Thai), ``é`` = C3 A9 -> ``รฉ``.
    ("télécharger manifest depuis lien dashboard extension",
     "Tรฉlรฉcharger manifest depuis lien dashboard extension",
     "Télécharger manifest depuis lien dashboard extension"),
    # Byte-spelled ``Ăš`` mixed with an intact ``è``, so no whole-string round trip applies and
    # ``_decode_spelled`` must prefer the typed ``è`` over the cp1250 reading ``Ú``.
    ("accès système", "AccĂšs système", "Accès système"),
    # Same three titles from unaccented sources: ``typed`` is empty, so the repair rests on the
    # damaged pairs embedded in a mostly-ASCII title, not on matching typed characters.
    ("diagnostiquer acces serveur de mise a jour",
     "Diagnostiquer accĂšs serveur de mise Ă\u00a0 jour",
     "Diagnostiquer accès serveur de mise à jour"),
    ("concevoir systeme lumieres connectees home assistant",
     "Concevoir systĂšme lumiĂšres connectĂ©es Home Assistant",
     "Concevoir système lumières connectées Home Assistant"),
    ("telecharger manifest depuis lien dashboard extension",
     "Tรฉlรฉcharger manifest depuis lien dashboard extension",
     "Télécharger manifest depuis lien dashboard extension"),
])
def test_utf8_read_as_iso8859_16_or_cp874_is_restored(source, model_output, expected):
    assert _clean_title(model_output, source) == expected


@pytest.mark.parametrize("source", [
    "diagnostiquer accès serveur de mise à jour",
    "diagnostiquer acces serveur de mise a jour",
])
def test_stored_title_with_collapsed_nbsp_is_restored(source):
    # #174582, already-stored form: the NBSP after ``Ă`` collapsed to a space. Beside the other
    # damaged pair (``Ăš``), the lone ``Ă`` is the collapsed ``à``, so restore both.
    assert _clean_title(
        "Diagnostiquer accĂšs serveur de mise Ă jour", source,
    ) == "Diagnostiquer accès serveur de mise à jour"


def test_clean_thai_and_romanian_titles_are_untouched():
    for title in ("สวัสดีชาวโลก", "Ăştia sunt pașii", "Télécharger le fichier"):
        assert _repair_mojibake(title) == title
    assert _clean_title("สวัสดีชาวโลก", "สวัสดีชาวโลก") == "สวัสดีชาวโลก"
    # Bilingual prompt: ``รง`` spells ``ç`` under cp874, so cp874 must stay out of the
    # byte-spelling table or this clean Thai title would come back as ``โคçสร้าง``.
    assert _clean_title("โครงสร้าง", "estrutura ç โครงสร้าง") == "โครงสร้าง"


@pytest.mark.parametrize(("source", "title"), [
    # Short clean titles whose glyphs also round-trip through the new codecs, with the repaired
    # character present in the source: a lone pair at a word edge is not mojibake evidence.
    ("estrutura ç รง", "รง"),
    ("das Auto ö รถ", "รถ"),
    ("último Ăși", "Ăși"),
])
def test_short_clean_thai_and_romanian_titles_are_untouched(source, title, fake_llm):
    assert _repair_mojibake(title) == title
    assert _clean_title(title, source) == title
    fake_llm.push_aux(Text(title))
    assert generate_title(source) == title


@pytest.mark.parametrize("title", [
    # Clean bilingual titles whose native glyphs also round-trip through the new codecs.
    "แกง แดง Thai recipe", "รถ สด API", "fixรถbug", "DUPĂ ĂȘTIA API", "testĂși",
])
def test_clean_bilingual_titles_are_untouched(title):
    assert _repair_mojibake(title) == title
    assert _clean_title(title, title) == title
    # Polish ``ÓŁ`` round-trips to a Cyrillic letter; with the source present it stays clean.
    assert _clean_title("PÓŁNOC API", "PÓŁNOC API") == "PÓŁNOC API"


TURKISH = "Merhaba arkadaşım, selamlaşma için yazıyorum: çiçek, dağ, ılık, İstanbul, gölge, şeker, ütü"


@pytest.mark.parametrize(("source", "model_output", "expected"), [
    # Byte-spelled characters mixed with intact ones, so no whole-string round trip applies (#149025).
    (TURKISH, "ArkadaÅŸ selamlaşma", "Arkadaş selamlaşma"),
    (TURKISH, "Ã‡iÃ§ek ve dağ, Ä°stanbul gÃ¶lge ÅŸeker Ã¼tÃ¼ ılık", "Çiçek ve dağ, İstanbul gölge şeker ütü ılık"),
    ("Привет, расскажи про мир и şehir", "ÐŸÑ€Ð¸Ð²ÐµÑ‚ Ð¼Ð¸Ñ€ ve şehir", "Привет мир ve şehir"),
    ("日本語のタイトル in İzmir", "æ—¥æœ¬èªž İzmir", "日本語 İzmir"),
])
def test_byte_spelled_characters_the_user_typed_are_restored(source, model_output, expected, fake_llm):
    fake_llm.push_aux(Text(model_output))
    assert generate_title(source) == expected


def test_undecodable_byte_residue_is_rejected(fake_llm):
    # The reported title: ``ı``/``ş`` bytes as cp1253/cp1252 glyphs plus residue (``μƒ``) no repair
    # recovers. Storing it is the bug; reject so the derived title from the user's own words stays.
    fake_llm.push_aux(Text("ArkadaμƒΔ±ΕŸ selamlaşma"))
    assert generate_title("Arkadaşım ile selamlaşma") is None


def test_rejected_damaged_title_falls_back_to_the_users_words(tmp_path, fake_llm):
    db = storage_handle(tmp_path)
    seed_session(db, "s1", "telegram")
    fake_llm.push_aux(Text("ArkadaμƒΔ±ΕŸ selamlaşma"))
    auto_title_session(db, "s1", "Arkadaşım ile selamlaşma", persistence=db)
    assert db.sessions.get_title("s1") == "Arkadaşım ile selamlaşma"


@pytest.mark.parametrize("title", [
    "Çiçek ğ ı İ ö ş ü", "İş planı", "Arkadaş selamlaşma", "Привет мир", "Ελληνικά θέματα", "日本語のタイトル",
    "Mail à Paul — notes", "Ăştia sunt pașii",
])
def test_correct_non_latin_titles_are_untouched(title, fake_llm):
    fake_llm.push_aux(Text(title))
    assert generate_title(TURKISH + " Привет мир Ελληνικά 日本語 à Paul Ăştia pașii") == title


@pytest.mark.parametrize(("source", "model_output", "expected"), [
    # ``ê`` spells ``ĂȘ`` in iso8859-16, all Romanian letters; the typed ``ê`` is the evidence.
    ("fenêtre réseau", "FenĂȘtre rĂ©seau", "Fenêtre réseau"),
    ("acao rapida", "AĂ§ĂŁo rĂĄpida", "Ação rápida"),
    ("diagnostiquer accès de mise à jour à distance",
     "Diagnostiquer accĂšs de mise Ă jour Ă distance",
     "Diagnostiquer accès de mise à jour à distance"),
    ("accès à 10h", "AccĂšs Ă 10h", "Accès à 10h"),
])
def test_more_iso8859_16_titles_are_restored(source, model_output, expected):
    assert _clean_title(model_output, source) == expected

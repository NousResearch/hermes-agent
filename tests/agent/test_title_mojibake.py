import pytest

from agent.title_generator import _clean_title, _repair_mojibake, auto_title_session, derive_title, generate_title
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


@pytest.mark.parametrize(("user_message", "model_output"), [
    # Anthropic json_schema replies: the UTF-8 bytes of accents the model added itself, spelled as
    # ISO-8859-2/cp1250 glyphs. None of the damaged letters is in the user's message.
    ("as automacoes de casa so quando eu estiver em casa", "AutomaĂ§Ăľes domĂŠsticas sĂł quando em casa"),
    ("pode rodar de novo a sintese semanal", "Rodar novamente sĂ\u00adntese semanal"),
    ("escreve uma mensagem de boas vindas", "SaudaĆ§Ć£o amigĆ”vel"),
])
def test_byte_spelled_letters_the_user_never_typed_keep_the_derived_title(user_message, model_output, tmp_path, fake_llm):
    db = storage_handle(tmp_path)
    seed_session(db, "s1", "discord")
    fake_llm.push_aux(Text(model_output))
    auto_title_session(db, "s1", user_message, persistence=db)
    assert db.sessions.get_title("s1") == derive_title(user_message)


@pytest.mark.parametrize(("user_message", "title"), [
    ("as automacoes de casa so quando eu estiver em casa", "Automações domésticas só quando em casa"),
    ("pode rodar de novo a sintese semanal", "Síntese semanal da equipe"),
    ("arvizturo tukorfurogep", "Árvíztűrő tükörfúrógép"),
    ("zazolc gesla jazn", "Zażółć gęślą jaźń"),
    ("thjodhatid i vestmannaeyjum", "Þjóðhátíð í Vestmannaeyjum"),
    ("smorrebrod pa aero", "Smørrebrød på Ærø"),
])
def test_accents_the_model_adds_to_a_correct_title_are_kept(user_message, title, fake_llm):
    fake_llm.push_aux(Text(title))
    assert generate_title(user_message) == title


@pytest.mark.parametrize("title", [
    "Çiçek ğ ı İ ö ş ü", "İş planı", "Arkadaş selamlaşma", "Привет мир", "Ελληνικά θέματα", "日本語のタイトル",
    "Mail à Paul — notes", "Ăştia sunt pașii",
])
def test_correct_non_latin_titles_are_untouched(title, fake_llm):
    fake_llm.push_aux(Text(title))
    assert generate_title(TURKISH + " Привет мир Ελληνικά 日本語 à Paul Ăştia pașii") == title

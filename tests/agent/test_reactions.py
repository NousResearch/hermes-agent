"""Behavior tests for the token-free reaction detector."""

import pytest

from agent.reactions import VIBE, detect_reaction

# One or two real expressions per language, the way a person writes them in a chat.
AFFECTION = [
    ("en", "Good Bot!"),
    ("en", "ily"),
    ("en", "thank you"),
    ("en", "ty"),
    ("pt", "obrigado"),
    ("pt", "Obrigada!"),
    ("pt", "muito obrigado, funcionou"),
    ("pt", "valeu"),
    ("pt", "te amo"),
    ("es", "mil gracias"),
    ("es", "te quiero"),
    ("fr", "merci beaucoup"),
    ("fr", "mille mercis"),
    ("it", "grazie mille"),
    ("it", "ti voglio bene"),
    ("de", "vielen Dank"),
    ("de", "danke schön"),
    ("nl", "bedankt"),
    ("nl", "dank je"),
    ("sv", "tusen tack"),
    ("da", "tusind tak"),
    ("nb", "tusen takk"),
    ("fi", "kiitos paljon"),
    ("pl", "dziękuję"),
    ("pl", "dzieki"),
    ("cs", "děkuji"),
    ("sk", "ďakujem"),
    ("hu", "köszönöm"),
    ("hu", "köszi"),
    ("ro", "mulțumesc"),
    ("ro", "mersi"),
    ("el", "ευχαριστώ"),
    ("ru", "спасибо"),
    ("uk", "дякую"),
    ("tr", "teşekkürler"),
    ("tr", "sağol"),
    ("ar", "شكرا"),
    ("ar", "متشكر"),
    ("he", "תודה"),
    ("fa", "ممنون"),
    ("hi", "धन्यवाद"),
    ("hi", "शुक्रिया"),
    ("bn", "ধন্যবাদ"),
    ("bn", "শুকরিয়া"),
    ("ur", "شکریہ"),
    ("id", "terima kasih"),
    ("ms", "makasih"),
    ("vi", "cảm ơn"),
    ("th", "ขอบคุณ"),
    ("ja", "ありがとう"),
    ("ko", "고마워요"),
    ("zh", "谢谢"),
    ("zh", "感謝"),
]


@pytest.mark.parametrize("language,text", AFFECTION)
def test_affection_fires_vibe(language, text):
    assert detect_reaction(text) == VIBE, language


@pytest.mark.parametrize("text", ["you're the best <3", "<33", "❤️", "🥰", "obrigado ❤"])
def test_hearts_and_faces_fire_vibe(text):
    assert detect_reaction(text) == VIBE


@pytest.mark.parametrize(
    "text",
    [
        "",
        None,
        "run the tests",
        "this is great",  # positive sentiment, NOT affection — must not fire
        "awesome work on the refactor",
        "it's broken </3",  # broken heart is not affection
        "the ferry departs at 3",  # 'ty' must be word-bounded, not match 'ferTY'-like
        "commit the changes",
        # A word that merely CONTAINS a gratitude stem stays neutral.
        "o campo é obrigatório",
        "obrigatoriedade do contrato",
        "colaborador novo no time",
        "desgracias",
        "thanksgiving dinner",
        "remercier quelqu'un",
        "disgrazia",
        "kasihan",
        "tackle the bug",
        "spasmodic",
    ],
)
def test_neutral_or_negative_does_not_fire(text):
    assert detect_reaction(text) is None


def test_case_insensitive_invariant():
    # Casing must never change the classification.
    for text in ("ILY", "iLy", "ily"):
        assert detect_reaction(text) == detect_reaction("ily")

    for text in ("OBRIGADO", "Obrigado", "obrigado", "DANKE", "Danke", "danke"):
        assert detect_reaction(text) == VIBE

"""Money with a magnitude, uppercase M, and the tilde in spoken text (#131094)."""

from speech.synthesis.text_normalize import prepare_spoken_text


def test_prepare_spoken_text_speaks_money_magnitude_before_the_currency():
    # #131094: the currency was expanded before the magnitude ("5 dollars metres", "2 eurosbn").
    assert prepare_spoken_text("The startup raised $5M last year.") == "The startup raised 5 million dollars last year."
    assert prepare_spoken_text("A €2bn deal.") == "A 2 billion euros deal."
    assert prepare_spoken_text("A US$300k salary.") == "A 300 thousand US dollars salary."
    assert prepare_spoken_text("They raised $1.5 billion.") == "They raised 1.5 billion dollars."
    assert prepare_spoken_text("A $2.5-million grant.") == "A 2.5 million dollars grant."
    assert prepare_spoken_text("NZ$40M and £2bn.") == "40 million New Zealand dollars and 2 billion pounds."
    # a magnitude letter must touch the amount
    assert prepare_spoken_text("A $5 t-shirt and $20 k-pop.") == "A 5 dollars t-shirt and 20 dollars k-pop."


def test_prepare_spoken_text_uppercase_m_is_never_metres():
    assert "metres" not in prepare_spoken_text("We hit 10M users.")
    assert prepare_spoken_text("It is 5 m deep and 1.3 mm thick.") == "It is 5 metres deep and 1.3 millimetres thick."
    assert "kilometres per hour" in prepare_spoken_text("Wind at 9 KM/H.")


def test_prepare_spoken_text_tilde_is_about_only_before_an_amount():
    assert prepare_spoken_text("It is ~5 km away and costs ~$20.") == "It is about 5 km away and costs about 20 dollars."
    # a home path keeps its "~" and is silenced like any other path
    assert prepare_spoken_text("Saved to ~/notes/todo.md for later.") == "Saved to for later."
    # any other "~" is not spoken
    assert prepare_spoken_text("Hi~! Nice and cozy~") == "Hi! Nice and cozy"

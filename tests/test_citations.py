from entsearch.generation.citations import REFUSAL, parse_citations, strip_invalid, validate_answer


def test_parse_and_validate():
    text = "Birthing parents get 20 weeks [conf_hr::1]. Apply in Workday [conf_hr::2][made_up::9]."
    assert parse_citations(text) == ["conf_hr::1", "conf_hr::2", "made_up::9"]
    a = validate_answer(text, ["conf_hr::1", "conf_hr::2"])
    assert a.cited_chunk_ids == ["conf_hr::1", "conf_hr::2"]
    assert a.invalid_citations == ["made_up::9"]
    assert "[made_up::9]" not in strip_invalid(a).text


def test_refusal_detected():
    assert validate_answer(REFUSAL, []).refused
    assert not validate_answer("20 weeks [a::0]", ["a::0"]).refused

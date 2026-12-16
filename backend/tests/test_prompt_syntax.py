import pytest

from better_diffusion_ui import prompt_syntax


def _rounded(chunks):
    return [[(text, round(weight, 4)) for text, weight in chunk] for chunk in chunks]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a (b) [c] d", [[("a ", 1.0), ("b", 1.1), (" ", 1.0), ("c", 0.9091), (" d", 1.0)]]),
        ("((a)) (b:1.5) (c (d):0.5)", [[("a", 1.21), (" ", 1.0), ("b", 1.5), (" ", 1.0), ("c ", 0.5), ("d", 0.55)]]),
        ("a BREAK b BREAK", [[("a", 1.0)], [("b", 1.0)]]),
        ("(a BREAK b:2)", [[("a", 2.0)], [("b", 2.0)]]),
        (r"\(a\) \[b\] c\\", [[("(a) [b] c\\", 1.0)]]),
        ("a) b] c:1.2) time: 3", [[("a) b] c:1.2) time: 3", 1.0)]]),
        ("(a [b", [[("a ", 1.1), ("b", 1.0)]]),
        ("aBREAK BREAKb BREAK_c", [[("aBREAK BREAKb BREAK_c", 1.0)]]),
        ("a,BREAK,b", [[("a,", 1.0)], [(",b", 1.0)]]),
        ("", [[]]),
    ],
)
def test_parse(text, expected):
    assert _rounded(prompt_syntax.parse(text)) == expected


def test_disabled_keeps_text_and_plain_text_drops_syntax():
    assert prompt_syntax.chunks_of("(a:2) BREAK b", False) == [[("(a:2) BREAK b", 1.0)]]
    assert prompt_syntax.plain_text(prompt_syntax.parse("(a:2), [b] BREAK c")) == "a, b c"

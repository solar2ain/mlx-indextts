"""Sentence and clause priorities shared by both text frontends."""

_SENTENCE_ENDINGS = frozenset(".!?。！？…؟۔\n\r")
_CLAUSE_ENDINGS = frozenset(";:；：؛")
_SHORT_PAUSES = frozenset(",，、،-")
_CLOSING_MARKS = "\"'”’」』）》】〕〉)]"


def boundary_priority(tail: str, following: str) -> int:
    """Prefer sentence endings and keep closing punctuation with the sentence."""
    if following and following[0] in _CLOSING_MARKS:
        return 0
    tail = tail.rstrip(_CLOSING_MARKS)
    if not tail:
        return 0
    end = tail[-1]
    if end in ".,:，：" and len(tail) > 1 and tail[-2].isdigit() and following[:1].isdigit():
        return 0
    if end in _SENTENCE_ENDINGS:
        return 3
    if end in _CLAUSE_ENDINGS:
        return 2
    if end in _SHORT_PAUSES:
        return 1
    return 0

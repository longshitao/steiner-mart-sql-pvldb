"""Chinese numerals for rolling day-span surfaces (1–90)."""

from __future__ import annotations

_ONES = ["", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def cn_num(n: int) -> str:
    if n < 1 or n > 90:
        raise ValueError(n)
    if n < 10:
        return _ONES[n]
    if n == 10:
        return "十"
    if n < 20:
        return "十" + _ONES[n - 10]
    tens, ones = divmod(n, 10)
    head = _ONES[tens] + "十"
    return head if ones == 0 else head + _ONES[ones]

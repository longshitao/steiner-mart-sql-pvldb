"""Outermost FROM driving table (after WITH). Inner CTE FROM is ignored."""

from __future__ import annotations


def _mask_literals(sql: str) -> str:
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        c = sql[i]
        if c == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        if c == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _is_ident_char(c: str) -> bool:
    return c.isalnum() or c == "_"


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _read_ident(s: str, i: int) -> tuple[str | None, int]:
    i = _skip_ws(s, i)
    if i < len(s) and s[i] == '"':
        j = i + 1
        while j < len(s) and s[j] != '"':
            j += 1
        return (s[i + 1 : j], j + 1 if j < len(s) else j)
    if i >= len(s) or not (s[i].isalpha() or s[i] == "_"):
        return None, i
    j = i + 1
    while j < len(s) and _is_ident_char(s[j]):
        j += 1
    return s[i:j], j


def _kw_at(s: str, i: int, kw: str) -> int | None:
    i = _skip_ws(s, i)
    n = len(kw)
    if s[i : i + n].upper() != kw:
        return None
    end = i + n
    if end < len(s) and _is_ident_char(s[end]):
        return None
    if i > 0 and _is_ident_char(s[i - 1]):
        return None
    return end


def _skip_paren(s: str, i: int) -> int:
    depth = 0
    j = i
    while j < len(s):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return len(s)


def _skip_with(s: str, i: int) -> int:
    _, end = _with_cte_span(s, i)
    return end


def _with_cte_span(s: str, i: int) -> tuple[set[str], int]:
    names: set[str] = set()
    nxt = _kw_at(s, i, "WITH")
    if nxt is None:
        return names, i
    i = nxt
    rec = _kw_at(s, i, "RECURSIVE")
    if rec is not None:
        i = rec
    while True:
        name, i = _read_ident(s, i)
        if name:
            names.add(name.lower())
        i = _skip_ws(s, i)
        if i < len(s) and s[i] == "(":
            i = _skip_paren(s, i)
        as_ = _kw_at(s, i, "AS")
        if as_ is None:
            return names, i
        i = _skip_ws(s, as_)
        if i < len(s) and s[i] == "(":
            i = _skip_paren(s, i)
        i = _skip_ws(s, i)
        if i < len(s) and s[i] == ",":
            i += 1
            continue
        return names, i


def with_cte_names(sql: str) -> set[str]:
    """WITH 子句里的 CTE 名（小写）。最外层 FROM 若是 CTE，不算 invent 物理表。"""
    s = _mask_literals(sql)
    names, _ = _with_cte_span(s, 0)
    return names


def outer_from_table(sql: str) -> str | None:
    """Driving table of the outermost FROM (first table after WITH … SELECT)."""
    s = _mask_literals(sql)
    i = _skip_with(s, 0)
    depth = 0
    n = len(s)
    while i < n:
        if s[i] == "(":
            depth += 1
            i += 1
            continue
        if s[i] == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            nxt = _kw_at(s, i, "FROM")
            if nxt is not None:
                j = _skip_ws(s, nxt)
                if j < n and s[j] == "(":
                    return None
                only = _kw_at(s, j, "ONLY")
                if only is not None:
                    j = only
                name, j = _read_ident(s, j)
                if not name:
                    return None
                j = _skip_ws(s, j)
                if j < n and s[j] == ".":
                    name2, _j2 = _read_ident(s, j + 1)
                    if name2:
                        name = name2
                return name
        i += 1
    return None

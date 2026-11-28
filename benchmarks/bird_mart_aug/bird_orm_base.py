"""Lightweight SQLAlchemy 2.0-compatible Declarative ORM primitives for BIRD prep.

Keeps ``steiner`` runtime free of heavy external ORM dependencies while preserving
the exact compile-time SSOT contract used by ``_gen_schema_catalog.py`` and
``build_orm_search_index.py`` (``Base.registry.mappers``, ``mapper.columns``,
``col.foreign_keys``, ``col.comment``, ``col.info``, ``cls.__table__.info``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Mapped(Generic[T]):
    """Type annotation marker matching ``sqlalchemy.orm.Mapped``."""


class _SQLType:
    name: str = "VARCHAR"

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name


class String(_SQLType):
    name = "VARCHAR"


class Integer(_SQLType):
    name = "INTEGER"


class BigInteger(_SQLType):
    name = "BIGINT"


class Float(_SQLType):
    name = "DOUBLE"


class Boolean(_SQLType):
    name = "BOOLEAN"


class Date(_SQLType):
    name = "DATE"


class DateTime(_SQLType):
    name = "TIMESTAMP"


@dataclass(frozen=True)
class _FKTargetTable:
    name: str


@dataclass(frozen=True)
class _FKTargetColumn:
    table: _FKTargetTable
    name: str

    def __str__(self) -> str:
        return f"{self.table.name}.{self.name}"


class ForeignKey:
    """Column-level foreign key specification ``ForeignKey('parent.col')``."""

    def __init__(self, target: str) -> None:
        raw = str(target or "").strip()
        if "." not in raw:
            raise ValueError(f"ForeignKey target must be 'table.column', got {target!r}")
        tname, cname = raw.rsplit(".", 1)
        self.target = raw
        self.column = _FKTargetColumn(table=_FKTargetTable(name=tname), name=cname)

    def __repr__(self) -> str:
        return f"ForeignKey({self.target!r})"


@dataclass
class ORMColumn:
    key: str
    name: str
    type: _SQLType
    primary_key: bool = False
    nullable: bool = True
    comment: str = ""
    info: dict[str, Any] = field(default_factory=dict)
    foreign_keys: tuple[ForeignKey, ...] = ()


def mapped_column(*args: Any, **kwargs: Any) -> ORMColumn:
    col_name: str | None = None
    col_type: _SQLType = String()
    fks: list[ForeignKey] = []
    for arg in args:
        if isinstance(arg, str):
            col_name = arg
        elif isinstance(arg, ForeignKey):
            fks.append(arg)
        elif isinstance(arg, type) and issubclass(arg, _SQLType):
            col_type = arg()
        elif isinstance(arg, _SQLType):
            col_type = arg
    return ORMColumn(
        key=col_name or "",
        name=col_name or "",
        type=col_type,
        primary_key=bool(kwargs.get("primary_key", False)),
        nullable=bool(kwargs.get("nullable", True)),
        comment=str(kwargs.get("comment") or ""),
        info=dict(kwargs.get("info") or {}),
        foreign_keys=tuple(fks),
    )


@dataclass
class ORMTable:
    name: str
    columns: tuple[ORMColumn, ...]
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class ORMMapper:
    class_: type
    columns: tuple[ORMColumn, ...]


class ORMRegistry:
    def __init__(self) -> None:
        self.mappers: list[ORMMapper] = []


class _DeclarativeMeta(type):
    def __new__(mcls, name: str, bases: tuple[type, ...], namespace: dict[str, Any]) -> type:
        cls = super().__new__(mcls, name, bases, namespace)
        if not bases:
            cls.registry = ORMRegistry()  # type: ignore[attr-defined]
            return cls
        if "__tablename__" not in namespace:
            cls.registry = ORMRegistry()  # type: ignore[attr-defined]
            return cls
        tname = str(namespace["__tablename__"])
        targs = namespace.get("__table_args__")
        info: dict[str, Any] = {}
        if isinstance(targs, dict):
            info = dict(targs.get("info") or {})
        elif isinstance(targs, tuple):
            for item in targs:
                if isinstance(item, dict) and "info" in item:
                    info.update(dict(item["info"] or {}))
        cols: list[ORMColumn] = []
        for attr_name, val in namespace.items():
            if isinstance(val, ORMColumn):
                col = ORMColumn(
                    key=val.name or attr_name,
                    name=val.name or attr_name,
                    type=val.type,
                    primary_key=val.primary_key,
                    nullable=val.nullable,
                    comment=val.comment,
                    info=dict(val.info),
                    foreign_keys=val.foreign_keys,
                )
                setattr(cls, attr_name, col)
                cols.append(col)
        cls.__table__ = ORMTable(name=tname, columns=tuple(cols), info=info)  # type: ignore[attr-defined]
        reg = getattr(cls, "registry", None)
        if isinstance(reg, ORMRegistry):
            reg.mappers.append(ORMMapper(class_=cls, columns=tuple(cols)))
        return cls


class DeclarativeBase(metaclass=_DeclarativeMeta):
    """Base class for generated per-database Declarative ORM models."""

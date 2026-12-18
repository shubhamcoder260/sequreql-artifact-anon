"""Clean AST role resolver (C1) and Gate-1 audit package for Spider-CU."""

from .role_resolver import (
    C1Verdict,
    InternalRefVerdict,
    c1_resolve_and_verify,
    extract_ast_roles,
)

__all__ = [
    "C1Verdict",
    "InternalRefVerdict",
    "c1_resolve_and_verify",
    "extract_ast_roles",
]

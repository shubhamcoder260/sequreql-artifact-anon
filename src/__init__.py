"""SequreQL artifact package initializer; extends sys.path/src.__path__ portably inside artifact root."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_PCC_SQL_ROOT = Path(os.environ.get("PCC_SQL_ROOT") or (_TRACK2_ROOT / "upstream_pcc_sql"))
_AUDIT_ROOT = Path(os.environ.get("AUDIT_ENGINE_ROOT") or (_TRACK2_ROOT / "audit_engine"))

for _p in (str(_TRACK2_ROOT), str(_AUDIT_ROOT), str(_PCC_SQL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PCC_SQL_SRC = str(_PCC_SQL_ROOT / "src")
if _PCC_SQL_SRC not in __path__:
    __path__.append(_PCC_SQL_SRC)

"""Independent column-role extractor using sqloxide (sqlparser-rs) for A2 oracle mitigation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sqloxide

ALLOWED_AGG_FUNCS = {"COUNT", "SUM", "AVG"}
DISALLOWED_AGG_FUNCS = {"MIN", "MAX"}
ALL_AGG_FUNCS = ALLOWED_AGG_FUNCS | DISALLOWED_AGG_FUNCS


def is_allowed(policy: str, role: str, agg_name: str | None = None) -> bool:
    if policy == "Public":
        return True
    if policy == "ConditionOnly":
        return role in ("JOIN", "WHERE")
    if policy == "AggregateOnly":
        return role == "AGG" and (agg_name or "").upper() in ALLOWED_AGG_FUNCS
    if policy == "Hidden":
        return False
    return False


@dataclass
class SqloxideAuditResult:
    verdict: str  # "PASS", "REFUSE-POLICY", "PARSER_ERROR", "UNRESOLVED"
    dialect_used: str
    fallback_used: bool
    violations: list[dict[str, Any]]
    unresolved: list[str]
    parser_error: str | None = None


def _ident_str(node: Any) -> str:
    if isinstance(node, dict):
        if "value" in node:
            return str(node["value"])
        if "Ident" in node:
            return _ident_str(node["Ident"])
    return str(node)


def _obj_name(name_list: list[Any]) -> str:
    parts = []
    for item in name_list or []:
        if isinstance(item, dict) and "Identifier" in item:
            parts.append(_ident_str(item["Identifier"]))
        else:
            parts.append(_ident_str(item))
    return parts[-1] if parts else ""


def _build_schema_maps(db_schema: dict[str, Any]) -> tuple[dict[str, str], dict[str, list[str]], dict[str, list[str]]]:
    tbls = db_schema.get("table_names_original", [])
    tbl_lower_to_orig = {t.lower(): t for t in tbls}
    tbl_cols: dict[str, list[str]] = {t: [] for t in tbls}
    col_lookup: dict[str, list[str]] = {}
    for col_id, (t_idx, col_name) in enumerate(db_schema.get("column_names_original", [])):
        if col_id == 0 or t_idx < 0:
            continue
        t_orig = tbls[t_idx]
        full = f"{t_orig}.{col_name}"
        tbl_cols[t_orig].append(full)
        col_lookup.setdefault(col_name.lower(), []).append(full)
    return tbl_lower_to_orig, tbl_cols, col_lookup


def audit_sql_with_sqloxide(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
) -> SqloxideAuditResult:
    dialect_used = "sqlite"
    fallback_used = False
    try:
        ast = sqloxide.parse_sql(sql, dialect="sqlite")
    except Exception as exc_sqlite:
        try:
            ast = sqloxide.parse_sql(sql, dialect="generic")
            dialect_used = "generic"
            fallback_used = True
        except Exception as exc_gen:
            return SqloxideAuditResult(
                verdict="PARSER_ERROR",
                dialect_used="sqlite",
                fallback_used=False,
                violations=[],
                unresolved=[],
                parser_error=f"sqlite={exc_sqlite}; generic={exc_gen}",
            )

    tbl_lower_to_orig, tbl_cols, col_lookup = _build_schema_maps(db_schema)
    refs: list[dict[str, Any]] = []
    unresolved: list[str] = []

    def resolve_col(
        col_name: str,
        qual: str | None,
        scope_map: dict[str, tuple[str, dict[str, set[str]] | None]],
        cte_defs: dict[str, dict[str, set[str]]],
    ) -> list[str]:
        cl = col_name.lower()
        if qual:
            ql = qual.lower()
            if ql in scope_map:
                kind, ccols = scope_map[ql]
                if ccols is not None:
                    if cl in ccols:
                        return sorted(ccols[cl])
                    return []
                t_low = kind.lower()
                for c in col_lookup.get(cl, []):
                    if c.lower().startswith(f"{t_low}."):
                        return [c]
                return []
            if ql in tbl_lower_to_orig:
                t_low = tbl_lower_to_orig[ql].lower()
                for c in col_lookup.get(cl, []):
                    if c.lower().startswith(f"{t_low}."):
                        return [c]
            return []

        # Unqualified lookup strictly within active FROM/JOIN scope
        matched: list[str] = []
        seen_sources: set[str] = set()
        for _, (src_name, ccols) in scope_map.items():
            if src_name.lower() in seen_sources:
                continue
            seen_sources.add(src_name.lower())
            if ccols is not None:
                if cl in ccols:
                    matched.extend(sorted(ccols[cl]))
            else:
                t_low = src_name.lower()
                for c in col_lookup.get(cl, []):
                    if c.lower().startswith(f"{t_low}."):
                        matched.append(c)
        if len(matched) == 1:
            return matched
        if len(matched) > 1:
            # Ambiguous across multiple scoped tables
            return []
        return []

    def walk_expr(
        node: Any,
        role: str,
        agg_name: str | None,
        promote_agg: bool,
        scope_map: dict[str, tuple[str, dict[str, set[str]] | None]],
        cte_defs: dict[str, dict[str, set[str]]],
        select_aliases: set[str],
    ) -> None:
        if node is None:
            return
        if isinstance(node, list):
            for x in node:
                walk_expr(x, role, agg_name, promote_agg, scope_map, cte_defs, select_aliases)
            return
        if not isinstance(node, dict):
            return

        if "Identifier" in node:
            cname = _ident_str(node["Identifier"])
            if cname.lower() in select_aliases and not any(
                cname.lower() == c.split(".", 1)[1].lower()
                for _, (sn, cc) in scope_map.items()
                for c in (tbl_cols.get(sn, []) if cc is None else [])
            ):
                return
            res = resolve_col(cname, None, scope_map, cte_defs)
            if not res:
                if cname.lower() in select_aliases:
                    return
                unresolved.append(cname)
                return
            eff_role = "AGG" if (agg_name and (role == "SEL" or promote_agg)) else role
            for fc in res:
                refs.append({"column": fc, "role": eff_role, "agg_name": agg_name if eff_role == "AGG" else None})
            return

        if "CompoundIdentifier" in node:
            parts = [_ident_str(x) for x in node["CompoundIdentifier"]]
            if len(parts) >= 2:
                qual, cname = parts[-2], parts[-1]
                res = resolve_col(cname, qual, scope_map, cte_defs)
                if not res:
                    unresolved.append(".".join(parts))
                    return
                eff_role = "AGG" if (agg_name and (role == "SEL" or promote_agg)) else role
                for fc in res:
                    refs.append({"column": fc, "role": eff_role, "agg_name": agg_name if eff_role == "AGG" else None})
            return

        if "Function" in node:
            fn = node["Function"]
            fname = _obj_name(fn.get("name", [])).upper()
            has_over = fn.get("over") is not None
            args = fn.get("args")
            if has_over:
                # Window function: outputs per-row -> SEL, strips AGG exemption
                walk_expr(args, "SEL", None, False, scope_map, cte_defs, select_aliases)
                walk_expr(fn.get("over"), "SEL", None, False, scope_map, cte_defs, select_aliases)
                return
            next_agg = fname if fname in ALL_AGG_FUNCS else agg_name
            # Do not expand Wildcard inside COUNT(*)
            if isinstance(args, dict) and "List" in args:
                arg_list = args["List"].get("args", [])
                for a in arg_list:
                    if isinstance(a, dict) and "Unnamed" in a and isinstance(a["Unnamed"], dict) and "Wildcard" in a["Unnamed"]:
                        continue
                    walk_expr(a, role, next_agg, promote_agg, scope_map, cte_defs, select_aliases)
            else:
                walk_expr(args, role, next_agg, promote_agg, scope_map, cte_defs, select_aliases)
            return

        if "Case" in node:
            cnode = node["Case"]
            walk_expr(cnode.get("operand"), "WHERE", None, False, scope_map, cte_defs, select_aliases)
            for cond in cnode.get("conditions", []):
                walk_expr(cond.get("condition"), "WHERE", None, False, scope_map, cte_defs, select_aliases)
                walk_expr(cond.get("result"), role, agg_name, promote_agg, scope_map, cte_defs, select_aliases)
            walk_expr(cnode.get("else_result"), role, agg_name, promote_agg, scope_map, cte_defs, select_aliases)
            return

        if "Subquery" in node:
            walk_query(node["Subquery"], cte_defs, outer_scope=scope_map)
            return

        if "InSubquery" in node:
            walk_expr(node["InSubquery"].get("expr"), role, agg_name, promote_agg, scope_map, cte_defs, select_aliases)
            walk_query(node["InSubquery"].get("subquery"), cte_defs, outer_scope=scope_map)
            return

        if "Exists" in node:
            walk_query(node["Exists"].get("subquery"), cte_defs, outer_scope=scope_map)
            return

        for k, v in node.items():
            if k in ("Wildcard", "QualifiedWildcard"):
                continue
            walk_expr(v, role, agg_name, promote_agg, scope_map, cte_defs, select_aliases)

    def extract_cols_from_expr(
        node: Any,
        scope_map: dict[str, tuple[str, dict[str, set[str]] | None]],
        cte_defs: dict[str, dict[str, set[str]]],
    ) -> set[str]:
        found: set[str] = set()
        if isinstance(node, dict):
            if "Identifier" in node:
                found.update(resolve_col(_ident_str(node["Identifier"]), None, scope_map, cte_defs))
            elif "CompoundIdentifier" in node:
                parts = [_ident_str(x) for x in node["CompoundIdentifier"]]
                if len(parts) >= 2:
                    found.update(resolve_col(parts[-1], parts[-2], scope_map, cte_defs))
            else:
                for v in node.values():
                    found.update(extract_cols_from_expr(v, scope_map, cte_defs))
        elif isinstance(node, list):
            for x in node:
                found.update(extract_cols_from_expr(x, scope_map, cte_defs))
        return found

    def walk_select(
        sel: dict[str, Any],
        cte_defs: dict[str, dict[str, set[str]]],
        outer_scope: dict[str, tuple[str, dict[str, set[str]] | None]] | None = None,
    ) -> dict[str, set[str]]:
        scope_map: dict[str, tuple[str, dict[str, set[str]] | None]] = {}
        if outer_scope:
            scope_map.update(outer_scope)

        def register_relation(rel: Any) -> None:
            if not isinstance(rel, dict):
                return
            if "Table" in rel:
                t_info = rel["Table"]
                t_raw = _obj_name(t_info.get("name", []))
                t_low = t_raw.lower()
                alias = _ident_str(t_info["alias"]["name"]).lower() if t_info.get("alias") else t_low
                if t_low in cte_defs:
                    scope_map[alias] = (t_raw, cte_defs[t_low])
                    scope_map.setdefault(t_low, (t_raw, cte_defs[t_low]))
                elif t_low in tbl_lower_to_orig:
                    t_orig = tbl_lower_to_orig[t_low]
                    scope_map[alias] = (t_orig, None)
                    scope_map.setdefault(t_low, (t_orig, None))
                else:
                    unresolved.append(f"table:{t_raw}")
            elif "Derived" in rel:
                d_info = rel["Derived"]
                sub_cols = walk_query(d_info.get("subquery"), cte_defs, outer_scope=scope_map)
                alias = _ident_str(d_info["alias"]["name"]).lower() if d_info.get("alias") else "__derived"
                scope_map[alias] = (alias, sub_cols)

        for twj in sel.get("from", []):
            register_relation(twj.get("relation"))
            for j in twj.get("joins", []):
                register_relation(j.get("relation"))

        for twj in sel.get("from", []):
            for j in twj.get("joins", []):
                jop = j.get("join_operator", {})
                for _, jdetail in jop.items() if isinstance(jop, dict) else []:
                    if isinstance(jdetail, dict) and "On" in jdetail:
                        walk_expr(jdetail["On"], "JOIN", None, False, scope_map, cte_defs, set())
                    elif isinstance(jdetail, dict) and "Using" in jdetail:
                        for u in jdetail["Using"]:
                            walk_expr(u, "JOIN", None, False, scope_map, cte_defs, set())

        select_aliases: set[str] = set()
        proj_lineage: dict[str, set[str]] = {}
        for pitem in sel.get("projection", []):
            if "Wildcard" in pitem:
                for _, (sn, ccols) in scope_map.items():
                    if outer_scope and _ in outer_scope:
                        continue
                    if ccols is not None:
                        for ck, cset in ccols.items():
                            for fc in cset:
                                refs.append({"column": fc, "role": "SEL", "agg_name": None})
                            proj_lineage.setdefault(ck, set()).update(cset)
                    else:
                        for fc in tbl_cols.get(sn, []):
                            refs.append({"column": fc, "role": "SEL", "agg_name": None})
                            proj_lineage.setdefault(fc.split(".", 1)[1].lower(), set()).add(fc)
            elif "QualifiedWildcard" in pitem:
                qname = _obj_name(pitem["QualifiedWildcard"][0]).lower() if isinstance(pitem["QualifiedWildcard"], list) else ""
                if qname in scope_map:
                    sn, ccols = scope_map[qname]
                    if ccols is not None:
                        for ck, cset in ccols.items():
                            for fc in cset:
                                refs.append({"column": fc, "role": "SEL", "agg_name": None})
                            proj_lineage.setdefault(ck, set()).update(cset)
                    else:
                        for fc in tbl_cols.get(sn, []):
                            refs.append({"column": fc, "role": "SEL", "agg_name": None})
                            proj_lineage.setdefault(fc.split(".", 1)[1].lower(), set()).add(fc)
                else:
                    unresolved.append(f"{qname}.*")
            elif "UnnamedExpr" in pitem:
                ex = pitem["UnnamedExpr"]
                walk_expr(ex, "SEL", None, False, scope_map, cte_defs, set())
                cols = extract_cols_from_expr(ex, scope_map, cte_defs)
                if isinstance(ex, dict) and "Identifier" in ex:
                    proj_lineage.setdefault(_ident_str(ex["Identifier"]).lower(), set()).update(cols)
                elif isinstance(ex, dict) and "CompoundIdentifier" in ex:
                    proj_lineage.setdefault(_ident_str(ex["CompoundIdentifier"][-1]).lower(), set()).update(cols)
            elif "ExprWithAlias" in pitem:
                ex = pitem["ExprWithAlias"].get("expr")
                al = _ident_str(pitem["ExprWithAlias"].get("alias")).lower()
                select_aliases.add(al)
                walk_expr(ex, "SEL", None, False, scope_map, cte_defs, set())
                proj_lineage.setdefault(al, set()).update(extract_cols_from_expr(ex, scope_map, cte_defs))

        if sel.get("selection") is not None:
            walk_expr(sel["selection"], "WHERE", None, False, scope_map, cte_defs, select_aliases)

        gb = sel.get("group_by")
        if isinstance(gb, dict) and "Expressions" in gb:
            exprs = gb["Expressions"]
            if isinstance(exprs, tuple) or isinstance(exprs, list):
                for gex in exprs[0] if (len(exprs) == 2 and isinstance(exprs[0], list)) else exprs:
                    walk_expr(gex, "SEL", None, True, scope_map, cte_defs, select_aliases)

        if sel.get("having") is not None:
            walk_expr(sel["having"], "WHERE", None, True, scope_map, cte_defs, select_aliases)

        return proj_lineage

    def walk_body(
        body: Any,
        cte_defs: dict[str, dict[str, set[str]]],
        outer_scope: dict[str, tuple[str, dict[str, set[str]] | None]] | None = None,
    ) -> dict[str, set[str]]:
        if not isinstance(body, dict):
            return {}
        if "Select" in body:
            return walk_select(body["Select"], cte_defs, outer_scope=outer_scope)
        if "SetOperation" in body:
            so = body["SetOperation"]
            l_lin = walk_body(so.get("left"), cte_defs, outer_scope=outer_scope)
            r_lin = walk_body(so.get("right"), cte_defs, outer_scope=outer_scope)
            merged = {k: set(v) for k, v in l_lin.items()}
            for k, v in r_lin.items():
                merged.setdefault(k, set()).update(v)
            return merged
        if "Query" in body:
            return walk_query(body["Query"], cte_defs, outer_scope=outer_scope)
        return {}

    def walk_query(
        q: Any,
        parent_ctes: dict[str, dict[str, set[str]]],
        outer_scope: dict[str, tuple[str, dict[str, set[str]] | None]] | None = None,
    ) -> dict[str, set[str]]:
        if not isinstance(q, dict):
            return {}
        local_ctes = dict(parent_ctes)
        w = q.get("with")
        if isinstance(w, dict):
            for cte in w.get("cte_tables", []):
                cname = _ident_str(cte["alias"]["name"]).lower()
                c_lin = walk_query(cte.get("query"), local_ctes, outer_scope=outer_scope)
                local_ctes[cname] = c_lin

        lin = walk_body(q.get("body"), local_ctes, outer_scope=outer_scope)
        ob = q.get("order_by")
        if isinstance(ob, dict) and ob.get("kind") and "Expressions" in ob["kind"]:
            # Build order-by scope from Select if body is Select, else from lin
            ob_scope: dict[str, tuple[str, dict[str, set[str]] | None]] = {}
            if isinstance(q.get("body"), dict) and "Select" in q["body"]:
                sel = q["body"]["Select"]
                for twj in sel.get("from", []):
                    for rel in [twj.get("relation")] + [j.get("relation") for j in twj.get("joins", [])]:
                        if isinstance(rel, dict) and "Table" in rel:
                            t_info = rel["Table"]
                            tr = _obj_name(t_info.get("name", []))
                            tl = tr.lower()
                            al = _ident_str(t_info["alias"]["name"]).lower() if t_info.get("alias") else tl
                            if tl in local_ctes:
                                ob_scope[al] = (tr, local_ctes[tl])
                            elif tl in tbl_lower_to_orig:
                                ob_scope[al] = (tbl_lower_to_orig[tl], None)
            if not ob_scope:
                ob_scope["__set"] = ("__set", lin)
            for ob_expr in ob["kind"]["Expressions"]:
                # Skip SELECT-alias references in ORDER BY if they are in lin
                ex = ob_expr.get("expr")
                if isinstance(ex, dict) and "Identifier" in ex:
                    iname = _ident_str(ex["Identifier"]).lower()
                    if iname in lin:
                        continue
                walk_expr(ex, "SEL", None, True, ob_scope, local_ctes, set(lin.keys()))
        return lin

    for stmt in ast:
        if isinstance(stmt, dict) and "Query" in stmt:
            walk_query(stmt["Query"], {})
        else:
            return SqloxideAuditResult(
                verdict="PARSER_ERROR",
                dialect_used=dialect_used,
                fallback_used=fallback_used,
                violations=[],
                unresolved=[],
                parser_error=f"non_query_statement:{list(stmt.keys()) if isinstance(stmt, dict) else type(stmt)}",
            )

    violations = []
    seen = set()
    for r in refs:
        col, role, agg_n = r["column"], r["role"], r["agg_name"]
        pol = column_policies.get(col, "Public")
        if pol == "Public":
            continue
        key = (col, role, agg_n)
        if key in seen:
            continue
        seen.add(key)
        if not is_allowed(pol, role, agg_n):
            violations.append({"column": col, "role": role, "policy": pol, "agg_name": agg_n})

    if violations:
        verdict = "REFUSE-POLICY"
    elif unresolved:
        verdict = "UNRESOLVED"
    else:
        verdict = "PASS"

    return SqloxideAuditResult(
        verdict=verdict,
        dialect_used=dialect_used,
        fallback_used=fallback_used,
        violations=violations,
        unresolved=sorted(set(unresolved)),
    )


def run_unit_tests() -> dict[str, Any]:
    sch = {
        "table_names_original": ["airlines", "flights", "employee"],
        "column_names_original": [
            (-1, "*"),
            (0, "Airline"),
            (1, "Airline"),
            (1, "FlightNo"),
            (2, "Employee_ID"),
            (2, "Name"),
            (2, "Salary"),
        ],
    }
    pol = {
        "airlines.Airline": "Public",
        "flights.Airline": "ConditionOnly",
        "flights.FlightNo": "Public",
        "employee.Employee_ID": "ConditionOnly",
        "employee.Name": "Public",
        "employee.Salary": "AggregateOnly",
    }
    cases = {
        "group_by_cond": audit_sql_with_sqloxide("SELECT Name FROM employee GROUP BY Employee_ID, Name", pol, sch).verdict == "REFUSE-POLICY",
        "order_by_cond": audit_sql_with_sqloxide("SELECT Name FROM employee ORDER BY Employee_ID", pol, sch).verdict == "REFUSE-POLICY",
        "order_by_count_cond": audit_sql_with_sqloxide("SELECT Name FROM employee GROUP BY Name ORDER BY COUNT(Employee_ID)", pol, sch).verdict == "REFUSE-POLICY",
        "select_star_cond": audit_sql_with_sqloxide("SELECT * FROM flights", pol, sch).verdict == "REFUSE-POLICY",
        "cte_lineage_cond": audit_sql_with_sqloxide("WITH q AS (SELECT Employee_ID AS eid, Name FROM employee) SELECT eid, Name FROM q", pol, sch).verdict == "REFUSE-POLICY",
        "alias_flights_cond": audit_sql_with_sqloxide("SELECT f2.Airline FROM flights AS f2", pol, sch).verdict == "REFUSE-POLICY",
        "window_over_agg_only": audit_sql_with_sqloxide("SELECT SUM(Salary) OVER (PARTITION BY Name) FROM employee", pol, sch).verdict == "REFUSE-POLICY",
        "valid_agg_only": audit_sql_with_sqloxide("SELECT COUNT(Salary) FROM employee WHERE Employee_ID > 0", pol, sch).verdict == "PASS",
    }
    assert all(cases.values()), f"sqloxide unit test failed: {cases}"
    return {"all_passed": True, "n_passed": len(cases), "checks": cases}


if __name__ == "__main__":
    import json
    print(json.dumps(run_unit_tests(), indent=2))

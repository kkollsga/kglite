"""Non-fatal schema warnings for MATCH typos (DX / Lever 2).

A MATCH against an unknown node label or relationship type is legal Cypher
(it returns zero rows — a valid existence check), so kglite does *not* error.
But an unknown type is almost always a typo, the most common "why is my query
empty?" foot-gun, so the engine emits a non-fatal `warning:` to stderr with an
edit-distance "did you mean?" hint. These tests use `capfd` because the
warning is emitted at the fd level from the Rust extension.

The same warnings are also carried structurally on ``ResultView.diagnostics``
— one computation in the engine, two consumers (stderr for interactive users,
the field for programmatic and agent callers).
"""

from __future__ import annotations

import pandas as pd
import pytest

import kglite


def _graph() -> kglite.KnowledgeGraph:
    g = kglite.KnowledgeGraph()
    g.add_nodes(pd.DataFrame({"gid": [1, 2], "name": ["a", "b"]}), "Person", "gid", "name")
    g.add_connections(pd.DataFrame({"s": [1], "d": [2]}), "KNOWS", "Person", "s", "Person", "d")
    return g


def test_unknown_label_warns_with_hint(capfd):
    g = _graph()
    result = g.cypher("MATCH (n:Persn) RETURN n")
    assert len(result.to_list()) == 0  # still a valid, zero-row query
    err = capfd.readouterr().err
    assert "unknown node label 'Persn'" in err
    assert "Did you mean 'Person'?" in err


def test_unknown_relationship_warns_with_hint(capfd):
    g = _graph()
    g.cypher("MATCH (a:Person)-[:KNOWZ]->(b) RETURN a")
    err = capfd.readouterr().err
    assert "unknown relationship type 'KNOWZ'" in err
    assert "Did you mean 'KNOWS'?" in err


def test_mixed_alternation_warning_does_not_claim_no_rows(capfd):
    """An alternation matches through ANY branch, so one unknown branch is not "no rows"."""
    g = _graph()
    result = g.cypher("MATCH (a:Person)-[:MENTORS|KNOWS]->(b) RETURN a")
    assert len(result.to_list()) == 1  # the KNOWS branch matches
    err = capfd.readouterr().err
    assert "unknown relationship type 'MENTORS'" in err
    assert "returns no rows" not in err
    assert "can still return rows via 'KNOWS'" in err


def test_valid_query_emits_no_warning(capfd):
    g = _graph()
    g.cypher("MATCH (a:Person)-[:KNOWS]->(b) RETURN a")
    err = capfd.readouterr().err
    assert "unknown node label" not in err
    assert "unknown relationship type" not in err


# --- structured warnings via `.diagnostics` (agent-visible; no stderr needed) ---


def test_diagnostics_exposes_warnings():
    g = _graph()
    diag = g.cypher("MATCH (n:Persn) RETURN n").diagnostics
    assert diag is not None
    warnings = diag["warnings"]
    assert any("unknown node label 'Persn'" in w and "Did you mean 'Person'?" in w for w in warnings)


def test_diagnostics_warnings_empty_for_clean_query():
    g = _graph()
    diag = g.cypher("MATCH (a:Person)-[:KNOWS]->(b) RETURN a").diagnostics
    assert diag is not None
    assert diag["warnings"] == []


def test_diagnostics_shape_is_unchanged():
    """The dict keys are a pinned contract; the engine populating `warnings`
    must not have moved anything else."""
    g = _graph()
    diag = g.cypher("MATCH (n:Persn) RETURN n").diagnostics
    assert set(diag) == {
        "retrieval",
        "elapsed_ms",
        "timeout_ms",
        "row_limit",
        "total_rows",
        "warnings",
        "temporal",
    }
    # `temporal` is the valid-time echo; a statement with no context carries
    # the key as None (the serialized forms omit the object).
    assert diag["temporal"] is None
    assert isinstance(diag["elapsed_ms"], int)
    # `timed_out` is deliberately absent: it had no writer anywhere, so it read
    # False on every result — a fired deadline raises CypherTimeoutError rather
    # than returning partial rows. The set assertion above is what fails if it
    # ever comes back.
    # No `row_limit` was asked for, so neither the cap nor a pre-truncation
    # total exists. `test_row_limit.py` owns the populated cases.
    assert diag["row_limit"] is None
    assert diag["total_rows"] is None
    # The wheel still reports the caller-configured deadline (the in-memory
    # default is 180 s), not the instant core derived it from.
    assert diag["timeout_ms"] == 180_000
    assert all(isinstance(w, str) for w in diag["warnings"])


def test_diagnostics_warnings_survive_the_plan_cache():
    """The second run of a query is served from the plan cache, which returns
    before the schema pass. The warning must survive that — this is where the
    engine-side fix could regress silently, since run 1 keeps working."""
    g = _graph()
    query = "MATCH (n:Persn) RETURN n"
    first = g.cypher(query).diagnostics["warnings"]
    second = g.cypher(query).diagnostics["warnings"]
    assert first, first
    assert first == second


def test_mutation_diagnostics_carry_the_read_pattern_warning():
    """`MATCH (n:typo) SET ...` silently updates nothing — the same foot-gun in
    write clothing. A CREATE of an unseen type is not a typo and stays clean."""
    g = _graph()
    diag = g.cypher("MATCH (n:Persn) SET n.flag = true").diagnostics
    assert any("unknown node label 'Persn'" in w for w in diag["warnings"])
    clean = g.cypher("CREATE (:BrandNewType {gid: 99})").diagnostics
    assert clean["warnings"] == []


def test_procedure_scope_warning_reaches_diagnostics(capfd):
    """Procedure scoping is validated during execution, not at plan time, so
    its warning travels a different route to the same field."""
    g = _graph()
    diag = g.cypher("CALL pagerank({relationship: 'KNOWZ'}) YIELD node RETURN count(*) AS c").diagnostics
    capfd.readouterr()
    assert any("unknown relationship type 'KNOWZ'" in w for w in diag["warnings"]), diag


# --- projection + direction warnings (eval 2026-08-20 §3a / §3b) ---


def _maritime() -> kglite.KnowledgeGraph:
    """The eval's shape: voyages arriving at ports, vessels whose IMO lives
    under `imo_number`, and a `flag` set on exactly one vessel."""
    g = kglite.KnowledgeGraph()
    g.add_nodes(pd.DataFrame({"pid": [1, 2], "name": ["Bergen", "Oslo"]}), "Port", "pid", "name")
    g.add_nodes(pd.DataFrame({"vid": [10, 11], "name": ["V-1", "V-2"]}), "Voyage", "vid", "name")
    g.add_nodes(
        pd.DataFrame(
            {
                "sid": [100, 101, 102],
                "name": ["Nordic", "Baltic", "Arctic"],
                "imo_number": ["9123456", "9234567", "9345678"],
                "flag": ["NO", None, None],
            }
        ),
        "Vessel",
        "sid",
        "name",
    )
    g.add_connections(pd.DataFrame({"s": [10, 11], "d": [1, 2]}), "ARRIVES_AT", "Voyage", "s", "Port", "d")
    return g


def test_projection_of_absent_property_warns(capfd):
    """The eval's `RETURN v.imo`: three rows of nulls, and before this the only
    signal was that the column was empty."""
    g = _maritime()
    result = g.cypher("MATCH (v:Vessel) RETURN v.name, v.imo")
    assert [row["v.imo"] for row in result.to_list()] == [None, None, None]
    warnings = result.diagnostics["warnings"]
    assert any("RETURN projects property 'imo'" in w and "no Vessel node has" in w for w in warnings), warnings
    assert "warning: RETURN projects property 'imo'" in capfd.readouterr().err
    # `imo` is not a typo for `imo_number` by the measured suggestion rule
    # (7 edits), and the rule's whole point is "genuinely close, or silent".
    # A real typo does get the hint.
    typo = g.cypher("MATCH (v:Vessel) RETURN v.imo_numbr").diagnostics["warnings"]
    assert any("Did you mean 'imo_number'?" in w for w in typo), typo
    capfd.readouterr()


def test_sparse_property_does_not_warn():
    """`flag` is set on one vessel of three — sparse, not absent. The metadata
    records it, so the projection is silent (this is the false-positive guard
    that lets the warning be trusted)."""
    g = _maritime()
    diag = g.cypher("MATCH (v:Vessel) RETURN v.flag").diagnostics
    assert diag["warnings"] == []


def test_reversed_relationship_direction_warns(capfd):
    """The eval's zeros table, verbatim: `(p:Port)-[:ARRIVES_AT]->(v:Voyage)`
    counts 0 because every ARRIVES_AT edge runs Voyage→Port."""
    g = _maritime()
    result = g.cypher("MATCH (p:Port)-[:ARRIVES_AT]->(v:Voyage) RETURN count(*) AS n")
    assert result.to_list()[0]["n"] == 0
    warnings = result.diagnostics["warnings"]
    assert any("'ARRIVES_AT'" in w and "Voyage → Port" in w and "matches no edges" in w for w in warnings), warnings
    assert "Reverse the arrow?" in capfd.readouterr().err


def test_correct_relationship_direction_does_not_warn():
    g = _maritime()
    result = g.cypher("MATCH (v:Voyage)-[:ARRIVES_AT]->(p:Port) RETURN count(*) AS n")
    assert result.to_list()[0]["n"] == 2
    assert result.diagnostics["warnings"] == []


def test_new_warnings_survive_the_plan_cache():
    """Same cache-hit contract D1p established, for the two new families."""
    g = _maritime()
    for query in (
        "MATCH (v:Vessel) RETURN v.imo",
        "MATCH (p:Port)-[:ARRIVES_AT]->(v:Voyage) RETURN count(*) AS n",
    ):
        first = g.cypher(query).diagnostics["warnings"]
        second = g.cypher(query).diagnostics["warnings"]
        assert first, query
        assert first == second, query


# --- declared-type mismatches (blind review 2026-08-22, F3) ---


def _declared() -> kglite.KnowledgeGraph:
    """A graph whose `Person.age` is a DDL-declared INTEGER — the only type
    knowledge the write path enforces, and therefore the only one this warning
    family trusts."""
    g = kglite.KnowledgeGraph()
    g.add_nodes(pd.DataFrame({"pid": [1, 2], "name": ["a", "b"], "age": [30, 40]}), "Person", "pid", "name")
    g.cypher("CREATE CONSTRAINT person_age_typed FOR (p:Person) REQUIRE p.age IS :: INTEGER")
    return g


def test_declared_type_mismatch_warns(capfd):
    """The blind reviewer's query: `> 'forty'` on an INTEGER property is null
    on every row, so the empty result was the only signal it was wrong."""
    g = _declared()
    rv = g.cypher("MATCH (p:Person) WHERE p.age > 'forty' RETURN p.name")
    assert rv.to_list() == []
    assert rv.warnings, rv.warnings
    assert len(rv.warnings) == 1, rv.warnings
    message = rv.warnings[0]
    assert "Person.age (declared INTEGER)" in message, message
    assert "STRING literal 'forty'" in message, message
    assert "filters out every row" in message, message
    assert "warning: WHERE compares Person.age" in capfd.readouterr().err


def test_declared_type_not_equals_says_it_matches_everything(capfd):
    """`<>` is the one operator whose cross-type answer is *true* (Neo4j
    equality semantics), so its message must not borrow the others' voice."""
    g = _declared()
    rv = g.cypher("MATCH (p:Person) WHERE p.age <> 'forty' RETURN p.name")
    assert len(rv.to_list()) == 2  # every row matches, exactly as claimed
    assert len(rv.warnings) == 1, rv.warnings
    assert "matches every row that has the property" in rv.warnings[0], rv.warnings
    assert "filters out" not in rv.warnings[0], rv.warnings
    capfd.readouterr()


def test_well_typed_and_undeclared_comparisons_stay_silent():
    """A comparable literal, and a property with no declaration behind it, are
    both left alone — observed metadata is not a declaration."""
    g = _declared()
    assert g.cypher("MATCH (p:Person) WHERE p.age > 30 RETURN p").warnings == []
    assert g.cypher("MATCH (p:Person) WHERE p.age > 30.5 RETURN p").warnings == []
    assert g.cypher("MATCH (p:Person) WHERE p.name > 5 RETURN p").warnings == []


# --- P-R4: the schema-definition source, parameters, `=~`, property pairs ---


def _schema_defined() -> kglite.KnowledgeGraph:
    """`Person.age` typed by ``define_schema()`` rather than by DDL — declared
    intent the write path does not enforce, so the message quotes the user's own
    lowercase word and says ``schema-defined``."""
    g = kglite.KnowledgeGraph()
    g.add_nodes(
        pd.DataFrame({"pid": [1, 2], "name": ["a", "b"], "age": [30, 40], "email": ["a@b", "c@d"]}),
        "Person",
        "pid",
        "name",
    )
    g.define_schema({"nodes": {"Person": {"types": {"age": "integer", "email": "string"}}}})
    return g


def test_schema_defined_type_mismatch_warns_in_the_users_vocabulary():
    g = _schema_defined()
    rv = g.cypher("MATCH (p:Person) WHERE p.age > 'forty' RETURN p.name")
    assert rv.to_list() == []
    assert len(rv.warnings) == 1, rv.warnings
    assert "Person.age (schema-defined integer)" in rv.warnings[0], rv.warnings
    assert "a STRING literal 'forty'" in rv.warnings[0], rv.warnings


def test_a_ddl_declaration_beats_a_conflicting_schema_type():
    """CYPHER.md's precedence: the declaration wins, and the message names the
    constraint the user wrote. The schema type says ``string``, under which the
    comparison would be well-typed and silent — so the warning's mere presence
    is the precedence assertion."""
    g = _schema_defined()
    g.define_schema({"nodes": {"Person": {"types": {"age": "string"}}}})
    g.cypher("CREATE CONSTRAINT person_age_typed FOR (p:Person) REQUIRE p.age IS :: INTEGER")
    rv = g.cypher("MATCH (p:Person) WHERE p.age > 'forty' RETURN p.name")
    assert len(rv.warnings) == 1, rv.warnings
    assert "Person.age (declared INTEGER)" in rv.warnings[0], rv.warnings
    assert "schema-defined" not in rv.warnings[0], rv.warnings


def test_an_unrecognised_schema_type_name_stays_silent():
    g = kglite.KnowledgeGraph()
    g.add_nodes(pd.DataFrame({"pid": [1], "name": ["a"], "sigil": ["x"]}), "Person", "pid", "name")
    g.define_schema({"nodes": {"Person": {"types": {"sigil": "unicorn"}}}})
    assert g.cypher("MATCH (p:Person) WHERE p.sigil > 5 RETURN p").warnings == []


def test_a_bound_parameter_is_classified_like_a_literal():
    g = _declared()
    rv = g.cypher("MATCH (p:Person) WHERE p.age > $cutoff RETURN p.name", params={"cutoff": "forty"})
    assert rv.to_list() == []
    assert len(rv.warnings) == 1, rv.warnings
    assert "Person.age (declared INTEGER)" in rv.warnings[0], rv.warnings
    assert "a STRING parameter $cutoff ('forty')" in rv.warnings[0], rv.warnings


def test_a_well_typed_parameter_is_silent():
    g = _declared()
    rv = g.cypher("MATCH (p:Person) WHERE p.age > $cutoff RETURN p.name", params={"cutoff": 30})
    assert len(rv.to_list()) == 1
    assert rv.warnings == []


def test_an_unbound_parameter_produces_no_type_warning(capfd):
    """The empty-params invocation binds nothing, so the family says nothing —
    the statement fails on the missing binding, not on a guess about its type.
    Warnings are emitted in `prepare`, before execution, so stderr would carry
    one if the family had fired."""
    g = _declared()
    try:
        g.cypher("MATCH (p:Person) WHERE p.age > $cutoff RETURN p.name")
        raise AssertionError("an unbound parameter must fail the query")
    except kglite.CypherExecutionError as error:
        assert "cutoff" in str(error)
    assert "WHERE compares" not in capfd.readouterr().err


def test_regex_on_a_non_string_declaration_warns():
    g = _declared()
    rv = g.cypher("MATCH (p:Person) WHERE p.age =~ '4.*' RETURN p.name")
    assert rv.to_list() == []
    assert len(rv.warnings) == 1, rv.warnings
    assert rv.warnings[0] == (
        "WHERE applies =~ to Person.age (declared INTEGER) — string predicates only match "
        "STRING values, so this filters out every row."
    )


def test_regex_on_a_string_property_is_silent():
    g = _schema_defined()
    assert g.cypher("MATCH (p:Person) WHERE p.email =~ 'a.*' RETURN p").warnings == []


def test_a_cross_family_property_pair_names_both_sides():
    g = _schema_defined()
    rv = g.cypher("MATCH (p:Person) WHERE p.age > p.email RETURN p.name")
    assert rv.to_list() == []
    assert len(rv.warnings) == 1, rv.warnings
    assert rv.warnings[0] == (
        "WHERE compares Person.age (schema-defined integer) with Person.email "
        "(schema-defined string) — a cross-type ordering comparison is null in openCypher, "
        "so this filters out every row."
    )


# --- null tests on an absent property ---


def _null_test(g, where):
    result = g.cypher(f"MATCH (v:Vessel) WHERE {where} RETURN count(*) AS c")
    return result.to_list()[0]["c"], result.diagnostics["warnings"]


def test_is_null_on_an_absent_property_keeps_every_row_and_says_so():
    """`IS NULL` on a property no node has is true on every row. The old
    warning claimed the comparison "filters out every row" while the query
    returned all of them; the finding stays (it is still a likely typo), but
    worded for what the test does."""
    g = _maritime()
    for where in ("v.imo IS NULL", "NOT v.imo IS NOT NULL"):
        count, warnings = _null_test(g, where)
        assert count == 3, where
        assert not any("filters out every row" in w for w in warnings), (where, warnings)
        assert any("'imo'" in w and "no Vessel node has" in w and "true on every row" in w for w in warnings), (
            where,
            warnings,
        )


def test_is_not_null_on_an_absent_property_filters_every_row():
    g = _maritime()
    for where in ("v.imo IS NOT NULL", "NOT v.imo IS NULL"):
        count, warnings = _null_test(g, where)
        assert count == 0, where
        assert any("'imo'" in w and "filters out every row" in w for w in warnings), (where, warnings)


def test_the_current_version_idiom_on_a_declared_open_to_is_silent():
    """`WHERE n.valid_to IS NULL` on a label whose declared `to` no row
    carries yet: every row is current, the name is declared, not a typo."""
    g = kglite.KnowledgeGraph()
    g.cypher("UNWIND [1, 2] AS i CREATE (:Name {id: i, valid_from: date('2000-01-01')})")
    g.cypher("CALL db.temporal.declare({node: 'Name', from: 'valid_from', to: 'valid_to', convention: 'half_open'})")
    result = g.cypher("MATCH (n:Name) WHERE n.valid_to IS NULL RETURN count(*) AS c")
    assert result.to_list() == [{"c": 2}]
    assert result.diagnostics["warnings"] == []


def _claims(warnings):
    return {
        "every": any("filters out every row" in w for w in warnings),
        "nothing": any("filters out nothing" in w for w in warnings),
        "names": any("'imo'" in w and "no Vessel node has" in w for w in warnings),
    }


def test_a_null_test_over_a_wrapper_claims_nothing_about_the_rows():
    """Only a bare `v.imo` is known to be null on every row. `coalesce(v.imo,
    1)` is never null, `toString(v.imo)` always is: the warning must not claim
    either outcome for a wrapped property, only that the property is absent."""
    g = _maritime()
    for where, rows in (
        ("coalesce(v.imo, 1) IS NULL", 0),
        ("coalesce(v.imo, 1) IS NOT NULL", 3),
        ("toString(v.imo) IS NULL", 3),
        ("toString(v.imo) IS NOT NULL", 0),
    ):
        count, warnings = _null_test(g, where)
        assert count == rows, where
        assert _claims(warnings) == {"every": False, "nothing": False, "names": True}, (where, warnings)


def test_a_wrapped_declared_name_is_not_silenced():
    """The declared-name silence covers the bare current-version idiom, not a
    wrapper that drops every row — open or locked."""
    g = _maritime()
    g.define_schema({"nodes": {"Vessel": {"optional": ["imo"]}}})
    for locked in (False, True):
        if locked:
            g.lock_schema()
        count, warnings = _null_test(g, "coalesce(v.imo, 1) IS NULL")
        assert count == 0, locked
        assert _claims(warnings) == {"every": False, "nothing": False, "names": True}, (locked, warnings)
        count, warnings = _null_test(g, "v.imo IS NULL")
        assert (count, warnings) == (3, []), locked


def test_a_leaf_speaks_for_the_whole_where_only_when_it_decides_it():
    """A leaf that is null on every row decides the WHERE only through ANDs,
    one that is true on every row only through ORs (after pushing NOTs down);
    anywhere else the warning names the absent property and claims no count."""
    g = _maritime()
    for where, rows, claims in (
        ("NOT (v.imo IS NULL AND v.name = 'Nordic')", 2, (False, False)),
        ("v.imo = 1 OR v.name = 'Nordic'", 1, (False, False)),
        ("v.imo IS NULL AND v.name = 'Nordic'", 1, (False, False)),
        ("v.imo IS NULL OR v.name = 'Nordic'", 3, (False, True)),
        ("v.imo = 1 AND v.name = 'Nordic'", 0, (True, False)),
        ("NOT (v.imo IS NULL OR v.name = 'Nordic')", 0, (True, False)),
    ):
        count, warnings = _null_test(g, where)
        assert count == rows, where
        c = _claims(warnings)
        assert (c["every"], c["nothing"]) == claims and c["names"], (where, warnings)


def test_a_negated_in_over_an_empty_list_claims_no_row_count():
    """`null IN []` is false, not null, so `NOT v.imo IN []` keeps every row.
    Regression: it was worded "filters out every row"."""
    g = _maritime()
    for where, params, rows, every in (
        ("NOT v.imo IN $e", {"e": []}, 3, False),
        ("NOT v.imo IN []", {}, 3, False),
        ("NOT v.imo IN [1]", {}, 0, True),
        ("v.imo IN []", {}, 0, True),
        ("v.imo IN $e", {"e": []}, 0, True),
    ):
        result = g.cypher(f"MATCH (v:Vessel) WHERE {where} RETURN count(*) AS c", params=params)
        warnings = result.diagnostics["warnings"]
        assert result.to_list() == [{"c": rows}], where
        c = _claims(warnings)
        assert (c["every"], c["nothing"], c["names"]) == (every, False, True), (where, warnings)


def test_an_optional_match_where_claims_no_row_count():
    """An OPTIONAL MATCH's WHERE decides the optional binding; every outer row
    survives. Regression: it was worded "filters out every row"."""
    g = _maritime()
    for where, label in (("p.x = 1", "Port"), ("p.x IS NOT NULL", "Port"), ("v.x = 1", "Voyage")):
        result = g.cypher(
            f"MATCH (v:Voyage) OPTIONAL MATCH (v)-[:ARRIVES_AT]->(p:Port) WHERE {where} RETURN count(*) AS c"
        )
        warnings = result.diagnostics["warnings"]
        assert result.to_list() == [{"c": 2}], where
        assert not any("filters out" in w for w in warnings), (where, warnings)
        assert any("'x'" in w and f"no {label} node has" in w for w in warnings), (where, warnings)


def _pseudo_graph() -> kglite.KnowledgeGraph:
    """A type with a timeseries channel and configured spatial properties."""
    g = kglite.KnowledgeGraph()
    nodes = pd.DataFrame({"id": [1], "title": ["F1"], "lat": [60.0], "lon": [5.0], "wkt": ["POINT(5 60)"]})
    g.add_nodes(
        nodes,
        "Profile",
        "id",
        "title",
        column_types={"lat": "location.lat", "lon": "location.lon", "wkt": "geometry"},
    )
    g.add_timeseries(
        "Profile",
        data=pd.DataFrame({"id": [1, 1, 1], "year": [2000, 2000, 2001], "month": [1, 2, 1], "output": [1.0, 2.0, 3.0]}),
        fk="id",
        time_key=["year", "month"],
        channels=["output"],
        resolution="month",
    )
    return g


def test_timeseries_channel_and_spatial_properties_are_not_reported_absent():
    """`ts_*(n.channel)` and configured `n.location` / `n.geometry` return real
    values; the lint called them all-null and a locked schema refused them."""
    for locked in (False, True):
        g = _pseudo_graph()
        if locked:
            g.lock_schema()
        for ret, expected in (
            ("ts_sum(p.output, '2000')", 3.0),
            ("ts_at(p.output, '2000-1')", 1.0),
            ("ts_last(p.output)", 3.0),
            ("p.location", {"latitude": 60.0, "longitude": 5.0}),
            ("p.geometry", "POINT(5 60)"),
        ):
            result = g.cypher(f"MATCH (p:Profile) RETURN {ret} AS v")
            assert result.to_dicts() == [{"v": expected}], (locked, ret)
            assert result.warnings == [], (locked, ret, result.warnings)
        series = g.cypher("MATCH (p:Profile) RETURN ts_series(p.output, '2000', '2001') AS v")
        assert len(series.to_dicts()[0]["v"]) == 3
        assert series.warnings == [], (locked, series.warnings)


def test_typos_and_a_plain_channel_read_still_warn_and_lock_refuses_them():
    """A bare `p.output` is null (a channel exists only inside `ts_*`), so its
    warning is true; a typo beside a real channel is still a typo."""
    for expr, name in (("p.output", "output"), ("p.nonexistent", "nonexistent")):
        g = _pseudo_graph()
        result = g.cypher(f"MATCH (p:Profile) RETURN {expr} AS v")
        assert any(f"'{name}' which no Profile node has" in w for w in result.warnings), (expr, result.warnings)
        g.lock_schema()
        try:
            g.cypher(f"MATCH (p:Profile) RETURN {expr} AS v")
        except Exception as exc:
            assert f"Unknown property '{name}'" in str(exc), expr
        else:
            raise AssertionError(f"locked schema accepted {expr}")
    assert _pseudo_graph().cypher("MATCH (p:Profile) RETURN p.output AS v").to_dicts() == [{"v": None}]


def test_property_pattern_on_unseen_property_matches_like_where():
    """Regression #249: open-schema `{prop: val}` warns on MATCH and succeeds on MERGE/CREATE."""
    g = kglite.KnowledgeGraph()
    g.cypher("CREATE (:Rating {vessel: 'a'})")

    res = g.cypher("MATCH (r:Rating {year: 2026}) RETURN r")
    assert res.to_list() == []
    assert any("'year' which no Rating node has" in w for w in res.warnings)

    g.cypher("MERGE (r:Rating {vessel: 'b', year: 2026})")
    assert g.cypher("MATCH (r:Rating {year: 2026}) RETURN r.vessel AS v").to_list() == [{"v": "b"}]

    # Under lock_schema(), undeclared properties in `{...}` still raise SchemaError.
    g.lock_schema()
    with pytest.raises(kglite.SchemaError, match="Unknown property 'typo_col' on Rating"):
        g.cypher("MATCH (r:Rating {typo_col: 1}) RETURN r")
    with pytest.raises(kglite.SchemaError, match="Unknown property 'typo_col' on Rating"):
        g.cypher("MERGE (r:Rating {vessel: 'c', typo_col: 1})")


def test_locked_schema_accepts_ontology_declared_unwritten_property():
    """Regression #249: ontology-declared properties count as known under lock_schema()."""
    g = kglite.KnowledgeGraph()
    g.cypher("CREATE (:Rating {vessel: 'a'})")
    g.define_ontology(
        {
            "version": 1,
            "classes": {"Rating": {"property_types": {"year": "int"}}},
            "relationships": {},
        }
    )
    g.lock_schema()
    assert g.cypher("MATCH (r:Rating {year: 2026}) RETURN r").to_list() == []
    g.cypher("MERGE (r:Rating {vessel: 'b', year: 2026})")
    assert g.cypher("MATCH (r:Rating {year: 2026}) RETURN r.vessel AS v").to_list() == [{"v": "b"}]

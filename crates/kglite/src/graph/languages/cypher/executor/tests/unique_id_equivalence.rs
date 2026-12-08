//! Regression tests for `UniqueId(u)` vs `Int64(u)` equivalence across
//! DISTINCT, grouping, aggregates, set operations, window functions,
//! property-uniqueness stats, and UNIQUE / NODE KEY constraints (issue #262).

use super::*;
use crate::api::session::{execute_mut, execute_read, ExecuteOptions};

fn write(graph: &mut DirGraph, cypher: &str) {
    let params = HashMap::new();
    let opts = ExecuteOptions::new(&params);
    execute_mut(graph, cypher, &opts).unwrap_or_else(|e| panic!("write `{cypher}` failed: {e}"));
}

fn write_err(graph: &mut DirGraph, cypher: &str) -> String {
    let params = HashMap::new();
    let opts = ExecuteOptions::new(&params);
    match execute_mut(graph, cypher, &opts) {
        Ok(_) => panic!("expected write `{cypher}` to fail"),
        Err(e) => e.to_string(),
    }
}

fn read(graph: &DirGraph, cypher: &str) -> Vec<Vec<Value>> {
    let params = HashMap::new();
    let opts = ExecuteOptions::new(&params);
    execute_read(graph, cypher, &opts)
        .unwrap_or_else(|e| panic!("read `{cypher}` failed: {e}"))
        .result
        .rows
}

fn graph_with_auto_and_explicit_id() -> DirGraph {
    let mut g = DirGraph::new();
    // Advance auto-id to 1 so sum(DISTINCT n.id) distinguishes 1 from 1+1=2.
    write(&mut g, "CREATE (:Anchor)");
    // Auto-assigned id is Value::UniqueId(1); explicit id is Value::Int64(1).
    write(&mut g, "CREATE (:Item {tag: 'auto'})");
    write(&mut g, "CREATE (:Item {id: 1, tag: 'explicit'})");
    g
}

#[test]
fn distinct_grouping_and_aggregates_collapse_unique_id_and_equal_int64() {
    let g = graph_with_auto_and_explicit_id();

    // Top-level RETURN DISTINCT
    let distinct = read(&g, "MATCH (n:Item) RETURN DISTINCT n.id AS id");
    assert_eq!(
        distinct.len(),
        1,
        "RETURN DISTINCT must collapse UniqueId(1) and Int64(1)"
    );

    // Nested List / Map RETURN DISTINCT
    let nested = read(&g, "MATCH (n:Item) RETURN DISTINCT [n.id] AS l");
    assert_eq!(nested.len(), 1, "RETURN DISTINCT over list containing id");
    let nested_map = read(&g, "MATCH (n:Item) RETURN DISTINCT {k: n.id} AS m");
    assert_eq!(
        nested_map.len(),
        1,
        "RETURN DISTINCT over map containing id"
    );

    // GROUP BY (streaming / fused scan / materialized)
    let grouped = read(&g, "MATCH (n:Item) RETURN n.id AS id, count(*) AS c");
    assert_eq!(grouped.len(), 1, "GROUP BY n.id must produce one group");
    assert_eq!(grouped[0][1], Value::Int64(2));

    // Materialized GROUP BY (forced via WITH before aggregation)
    let mat_grouped = read(
        &g,
        "MATCH (n:Item) WITH n, n.tag AS t RETURN n.id AS id, count(*) AS c",
    );
    assert_eq!(mat_grouped.len(), 1);
    assert_eq!(mat_grouped[0][1], Value::Int64(2));

    // Fused OPTIONAL MATCH + grouped count
    let opt_grouped = read(
        &g,
        "MATCH (n:Item) OPTIONAL MATCH (n)-[:LINK]->(m) RETURN n.id AS id, count(m) AS c",
    );
    assert_eq!(opt_grouped.len(), 1);
    assert_eq!(opt_grouped[0][1], Value::Int64(0));

    // DISTINCT inside aggregates (sum must be 1, not 2)
    let agg = read(
        &g,
        "MATCH (n:Item) RETURN count(DISTINCT n.id) AS cd, \
         size(collect(DISTINCT n.id)) AS cl, sum(DISTINCT n.id) AS sd",
    );
    assert_eq!(agg[0][0], Value::Int64(1));
    assert_eq!(agg[0][1], Value::Int64(1));
    assert!(
        matches!(agg[0][2], Value::Int64(1) | Value::Float64(1.0)),
        "sum(DISTINCT n.id) should be 1, got {:?}",
        agg[0][2]
    );

    // mode() merges UniqueId(1) and Int64(1) into count 2 (beating a single 2)
    let mut g2 = graph_with_auto_and_explicit_id();
    write(&mut g2, "CREATE (:Item {id: 2, tag: 'other'})");
    let mode_rows = read(&g2, "MATCH (n:Item) RETURN mode(n.id) AS m");
    assert!(
        matches!(mode_rows[0][0], Value::UniqueId(1) | Value::Int64(1)),
        "mode() should pick 1 with frequency 2, got {:?}",
        mode_rows[0][0]
    );
}

#[test]
fn int64_and_float64_remain_distinct_in_distinct_and_grouping() {
    let mut g = DirGraph::new();
    write(&mut g, "CREATE (:Num {v: 1}), (:Num {v: 1.0})");
    let distinct = read(&g, "MATCH (n:Num) RETURN DISTINCT n.v AS v");
    assert_eq!(distinct.len(), 2, "Int64(1) and Float64(1.0) stay distinct");
    let count_d = read(&g, "MATCH (n:Num) RETURN count(DISTINCT n.v) AS c");
    assert_eq!(count_d[0][0], Value::Int64(2));
}

#[test]
fn set_operations_and_property_uniqueness_collapse_unique_id_and_int64() {
    let g = graph_with_auto_and_explicit_id();

    let union = read(
        &g,
        "MATCH (n:Item {tag: 'auto'}) RETURN n.id AS id \
         UNION \
         MATCH (n:Item {tag: 'explicit'}) RETURN n.id AS id",
    );
    assert_eq!(
        union.len(),
        1,
        "UNION must deduplicate UniqueId(1) and Int64(1)"
    );

    let union_all = read(
        &g,
        "MATCH (n:Item {tag: 'auto'}) RETURN n.id AS id \
         UNION ALL \
         MATCH (n:Item {tag: 'explicit'}) RETURN n.id AS id",
    );
    assert_eq!(union_all.len(), 2, "UNION ALL preserves both rows");

    let intersect = read(
        &g,
        "MATCH (n:Item {tag: 'auto'}) RETURN n.id AS id \
         INTERSECT \
         MATCH (n:Item {tag: 'explicit'}) RETURN n.id AS id",
    );
    assert_eq!(
        intersect.len(),
        1,
        "INTERSECT must match UniqueId(1) and Int64(1)"
    );

    let except = read(
        &g,
        "MATCH (n:Item {tag: 'auto'}) RETURN n.id AS id \
         EXCEPT \
         MATCH (n:Item {tag: 'explicit'}) RETURN n.id AS id",
    );
    assert_eq!(
        except.len(),
        0,
        "EXCEPT must subtract Int64(1) from UniqueId(1)"
    );

    let stats = read(
        &g,
        "CALL db.property_uniqueness({node_type: 'Item', property: 'id'}) \
         YIELD is_unique, violation_count, distinct_count \
         RETURN is_unique, violation_count, distinct_count",
    );
    assert_eq!(stats.len(), 1);
    assert_eq!(
        stats[0][0],
        Value::Boolean(false),
        "is_unique must be false"
    );
    assert_eq!(stats[0][1], Value::Int64(1), "violation_count must be 1");
    assert_eq!(stats[0][2], Value::Int64(1), "distinct_count must be 1");
}

#[test]
fn window_partition_and_ranks_treat_unique_id_and_int64_as_equal() {
    let mut g = graph_with_auto_and_explicit_id();
    write(&mut g, "CREATE (:Item {id: 2, tag: 'two'})");

    let rows = read(
        &g,
        "MATCH (n:Item) \
         RETURN n.tag AS tag, \
                count(*) OVER (PARTITION BY n.id) AS pcount, \
                rank() OVER (ORDER BY n.id) AS r, \
                dense_rank() OVER (ORDER BY n.id) AS dr \
         ORDER BY n.id, n.tag",
    );
    assert_eq!(rows.len(), 3);
    // Both 'auto' (UniqueId(1)) and 'explicit' (Int64(1)) share partition count 2 and rank 1
    assert_eq!(rows[0][1], Value::Int64(2));
    assert_eq!(rows[1][1], Value::Int64(2));
    assert_eq!(rows[0][2], Value::Int64(1));
    assert_eq!(rows[1][2], Value::Int64(1));
    assert_eq!(rows[0][3], Value::Int64(1));
    assert_eq!(rows[1][3], Value::Int64(1));
    // 'two' (Int64(2)) has rank 3, dense_rank 2
    assert_eq!(rows[2][1], Value::Int64(1));
    assert_eq!(rows[2][2], Value::Int64(3));
    assert_eq!(rows[2][3], Value::Int64(2));
}

#[test]
fn unique_and_node_key_constraints_reject_equal_unique_id_and_int64() {
    // 1. Live UNIQUE constraint on id rejects explicit Int64(0) when auto UniqueId(0) exists.
    let mut g = DirGraph::new();
    write(
        &mut g,
        "CREATE CONSTRAINT FOR (n:Item) REQUIRE n.id IS UNIQUE",
    );
    write(&mut g, "CREATE (:Item {tag: 'auto'})");
    let err = write_err(&mut g, "CREATE (:Item {id: 0, tag: 'dup'})");
    assert!(
        err.contains("UNIQUE") || err.contains("unique"),
        "unexpected error: {err}"
    );

    // 2. Retroactive CREATE CONSTRAINT rejects preexisting UniqueId(0) + Int64(0).
    let mut g2 = graph_with_auto_and_explicit_id();
    let err2 = write_err(
        &mut g2,
        "CREATE CONSTRAINT FOR (n:Item) REQUIRE n.id IS UNIQUE",
    );
    assert!(
        err2.contains("UNIQUE") || err2.contains("duplicate"),
        "unexpected error: {err2}"
    );

    // 3. Composite NODE KEY rejects (Int64(0), 'k') when (UniqueId(0), 'k') exists.
    let mut g3 = DirGraph::new();
    write(
        &mut g3,
        "CREATE CONSTRAINT FOR (n:Comp) REQUIRE (n.id, n.k) IS NODE KEY",
    );
    write(&mut g3, "CREATE (:Comp {k: 'a'})");
    let err3 = write_err(&mut g3, "CREATE (:Comp {id: 0, k: 'a'})");
    assert!(
        err3.contains("NODE KEY") || err3.contains("unique"),
        "unexpected error: {err3}"
    );

    // 4. Relationship UNIQUE rejects UniqueId(21) vs Int64(21) on an edge property.
    let mut g4 = DirGraph::new();
    write(&mut g4, "CREATE (:A {id: 10}), (:B {id: 20})");
    write(
        &mut g4,
        "CREATE CONSTRAINT FOR ()-[r:LINKS]-() REQUIRE r.ref_id IS UNIQUE",
    );
    // Insert first edge with UniqueId(21) copied from an auto-id node
    write(&mut g4, "CREATE (:Seed)");
    write(
        &mut g4,
        "MATCH (a:A), (b:B), (s:Seed) CREATE (a)-[:LINKS {ref_id: s.id}]->(b)",
    );
    let err4 = write_err(
        &mut g4,
        "MATCH (a:A), (b:B) CREATE (a)-[:LINKS {ref_id: 21}]->(b)",
    );
    assert!(
        err4.contains("UNIQUE") || err4.contains("unique"),
        "unexpected error: {err4}"
    );
}

#[test]
fn limit_capped_grouping_list_indexing_and_nested_unique_handle_unique_id() {
    let mut g = DirGraph::new();
    write(&mut g, "CREATE (:Anchor), (:Item {tag: 'a'})"); // Item gets UniqueId(1)

    // LIMIT-capped GROUP BY must collapse UniqueId(1) and Int64(1) before capping.
    let lim1 = read(
        &g,
        "MATCH (n:Item) UNWIND [n.id, 1] AS k RETURN k, count(*) AS c LIMIT 1",
    );
    assert_eq!(lim1.len(), 1);
    assert_eq!(lim1[0][1], Value::Int64(2));

    let lim2 = read(
        &g,
        "MATCH (n:Item) UNWIND [n.id, 1, 2] AS k RETURN k, count(*) AS c LIMIT 2",
    );
    assert_eq!(lim2.len(), 2);

    // List subscript, list slice, and range() accept UniqueId as integer.
    let indexed = read(
        &g,
        "MATCH (n:Item) RETURN ['x', 'y', 'z'][n.id] AS el, ['x', 'y', 'z'][n.id..] AS sl, range(n.id, 3) AS rg",
    );
    assert_eq!(indexed[0][0], Value::String("y".into()));
    assert_eq!(
        indexed[0][1],
        Value::List(vec![Value::String("y".into()), Value::String("z".into())])
    );
    assert_eq!(
        indexed[0][2],
        Value::List(vec![Value::Int64(1), Value::Int64(2), Value::Int64(3)])
    );

    // Nested List UNIQUE constraint rejects [Int64(1)] when [UniqueId(1)] exists.
    let mut g2 = DirGraph::new();
    write(
        &mut g2,
        "CREATE CONSTRAINT FOR (n:Tagged) REQUIRE n.tags IS UNIQUE",
    );
    write(&mut g2, "CREATE (:Anchor), (a:Tagged) SET a.tags = [a.id]");
    let err = write_err(&mut g2, "CREATE (:Tagged {tags: [1]})");
    assert!(
        err.contains("UNIQUE") || err.contains("unique"),
        "nested list UNIQUE must reject [Int64(1)] vs [UniqueId(1)]: {err}"
    );
}

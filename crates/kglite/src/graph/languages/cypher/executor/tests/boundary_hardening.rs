//! Regression tests for Wave 3 WAL, auto-id, and ontology secondary-label boundaries.

use super::*;
use crate::api::durable::DurabilityLevel;
use crate::api::io::{load_file, save_graph};
use crate::api::ontology_from_json;
use crate::api::session::{
    execute_mut, execute_read, open_path, CommitOutcome, ExecuteOptions, OpenSpec,
};
use crate::api::ManagedLabelState;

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

fn id_as_u32(v: &Value) -> u32 {
    crate::graph::schema::id_u32(v).unwrap_or_else(|| panic!("expected numeric id, got {v:?}"))
}

#[test]
fn wal_replay_preserves_next_auto_id_past_deleted_explicit_ids() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal_auto_id.kgl");

    {
        let mut spec = OpenSpec::writer();
        spec.durability = DurabilityLevel::Full;
        let opened = open_path(&path, &spec).unwrap();
        let params = HashMap::new();
        let opts = ExecuteOptions::new(&params);
        opened
            .session
            .execute_auto_commit("CREATE (:Item {id: 500})", &opts, 5)
            .unwrap();
        opened
            .session
            .execute_auto_commit("MATCH (n:Item {id: 500}) DELETE n", &opts, 5)
            .unwrap();
        // Drop without checkpointing so recovery replays the WAL.
    }

    let mut spec = OpenSpec::writer();
    spec.durability = DurabilityLevel::Full;
    let reopened = open_path(&path, &spec).unwrap();
    let params = HashMap::new();
    let opts = ExecuteOptions::new(&params);
    reopened
        .session
        .execute_auto_commit("CREATE (:Item {tag: 'fresh'})", &opts, 5)
        .unwrap();
    let snap = reopened.session.snapshot();
    let rows = read(&snap, "MATCH (n:Item {tag: 'fresh'}) RETURN n.id");
    assert!(
        id_as_u32(&rows[0][0]) > 500,
        "auto-id after WAL replay of deleted id 500 must exceed 500, got {:?}",
        rows[0][0]
    );
}

#[test]
fn integral_float_id_and_unseeded_save_preserve_auto_id_watermark() {
    // 1. Integral Float64 id advances next_auto_id immediately and after reload.
    let mut g = DirGraph::new();
    write(&mut g, "CREATE (:F {id: 42.0})");
    write(&mut g, "CREATE (:F {tag: 'auto'})");
    let rows = read(&g, "MATCH (n:F {tag: 'auto'}) RETURN n.id");
    assert!(
        id_as_u32(&rows[0][0]) >= 43,
        "auto-id must advance past integral float 42.0, got {:?}",
        rows[0][0]
    );

    // 2. Explicit high id inserted + deleted without seeding survives save/load.
    let dir = tempfile::tempdir().unwrap();
    let p1 = dir.path().join("unseeded_deleted.kgl");
    let mut g2 = DirGraph::new();
    write(&mut g2, "CREATE (:Item {id: 900})");
    write(&mut g2, "MATCH (n:Item {id: 900}) DELETE n");
    let mut g2 = std::sync::Arc::new(g2);
    save_graph(&mut g2, p1.to_str().unwrap()).unwrap();
    let mut reloaded = (*load_file(p1.to_str().unwrap()).unwrap()).clone();
    write(&mut reloaded, "CREATE (:Item {tag: 'after_load'})");
    let r1 = read(&reloaded, "MATCH (n:Item {tag: 'after_load'}) RETURN n.id");
    assert!(
        id_as_u32(&r1[0][0]) >= 901,
        "unseeded save must preserve deleted high id 900, got {:?}",
        r1[0][0]
    );

    // 3. Unseeded save with an untouched higher live id (1200) must also stay >= 1201.
    let p2 = dir.path().join("unseeded_higher_live.kgl");
    let mut g3 = DirGraph::new();
    write(&mut g3, "CREATE (:Item {id: 1200}), (:Item {id: 900})");
    write(&mut g3, "MATCH (n:Item {id: 900}) DELETE n");
    let mut g3 = std::sync::Arc::new(g3);
    save_graph(&mut g3, p2.to_str().unwrap()).unwrap();
    let mut reloaded3 = (*load_file(p2.to_str().unwrap()).unwrap()).clone();
    write(&mut reloaded3, "CREATE (:Item {tag: 'after_load'})");
    let r2 = read(&reloaded3, "MATCH (n:Item {tag: 'after_load'}) RETURN n.id");
    assert!(
        id_as_u32(&r2[0][0]) >= 1201,
        "unseeded save must exceed untouched live id 1200, got {:?}",
        r2[0][0]
    );
}

#[test]
fn wal_replay_preserves_managed_labels_after_materialize_and_dematerialize() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal_managed.kgl");
    let onto =
        ontology_from_json(r#"{"classes":{"Person":{},"Student":{"is_a":"Person"}}}"#).unwrap();

    // 1. Materialize without checkpointing -> crash/reopen -> managed_labels survives.
    {
        let mut spec = OpenSpec::writer();
        spec.durability = DurabilityLevel::Full;
        let opened = open_path(&path, &spec).unwrap();
        let mut tx = opened.session.begin();
        let working = tx.working_mut().unwrap();
        write(working, "CREATE (:Student {id: 1})");
        working.define_ontology(onto.clone()).unwrap();
        working.materialize_ontology(false).unwrap();
        assert!(matches!(
            opened.session.commit(tx, true),
            CommitOutcome::Committed { .. }
        ));
    }

    {
        let mut spec = OpenSpec::writer();
        spec.durability = DurabilityLevel::Full;
        let reopened = open_path(&path, &spec).unwrap();
        let snap = reopened.session.snapshot();
        assert_eq!(
            snap.managed_labels.get("Person"),
            Some(&ManagedLabelState::Closed),
            "WAL replay must preserve materialized managed_labels"
        );
        // New Student created after replay must still auto-stamp :Person.
        let params = HashMap::new();
        let opts = ExecuteOptions::new(&params);
        reopened
            .session
            .execute_auto_commit("CREATE (:Student {id: 2})", &opts, 5)
            .unwrap();
        let after = reopened.session.snapshot();
        let persons = read(&after, "MATCH (p:Person) RETURN count(p)");
        assert_eq!(persons[0][0], Value::Int64(2));

        // 2. Dematerialize without checkpointing -> reopen -> managed_labels cleared.
        let mut tx = reopened.session.begin();
        tx.working_mut().unwrap().dematerialize_ontology();
        assert!(matches!(
            reopened.session.commit(tx, true),
            CommitOutcome::Committed { .. }
        ));
    }

    let mut spec = OpenSpec::writer();
    spec.durability = DurabilityLevel::Full;
    let reopened2 = open_path(&path, &spec).unwrap();
    assert!(
        reopened2.session.snapshot().managed_labels.is_empty(),
        "WAL replay must preserve dematerialize_ontology()"
    );
}

#[test]
fn ontology_secondary_label_exempt_and_by_source_enforce_on_primary_only() {
    // 1. REMOVE n:Draft on primary_only ontology triggers required_relationship check.
    let mut g = DirGraph::new();
    let onto = ontology_from_json(
        r#"{
            "classes": { "Order": {}, "Customer": {} },
            "relationships": {
                "PLACED_BY": {
                    "domain": "Order",
                    "range": "Customer",
                    "required": true,
                    "exempt": { "required": ["Draft"] },
                    "enforcement": "error"
                }
            }
        }"#,
    )
    .unwrap();
    g.define_ontology(onto).unwrap();
    write(&mut g, "CREATE (:Order:Draft {id: 1})");
    let err = write_err(&mut g, "MATCH (o:Order {id: 1}) REMOVE o:Draft");
    assert!(
        err.contains("PLACED_BY") || err.contains("required"),
        "removing Draft exemption must trigger required_relationship: {err}"
    );

    // 2. REMOVE n:Legacy on primary_only ontology triggers edge required_property check.
    let mut g2 = DirGraph::new();
    let onto2 = ontology_from_json(
        r#"{
            "classes": { "Person": {}, "Company": {} },
            "relationships": {
                "WORKS_AT": {
                    "domain": "Person",
                    "range": "Company",
                    "required_properties": ["role"],
                    "exempt": { "required_properties": ["Legacy"] },
                    "enforcement": "error"
                }
            }
        }"#,
    )
    .unwrap();
    g2.define_ontology(onto2).unwrap();
    write(
        &mut g2,
        "CREATE (:Person:Legacy {id: 1})-[:WORKS_AT]->(:Company {id: 2})",
    );
    let err2 = write_err(&mut g2, "MATCH (p:Person {id: 1}) REMOVE p:Legacy");
    assert!(
        err2.contains("role") || err2.contains("WORKS_AT"),
        "removing Legacy exemption must re-judge incident edges: {err2}"
    );

    // 3. SET n:Historical on primary_only ontology triggers by_source edge check.
    let mut g3 = DirGraph::new();
    let onto3 = ontology_from_json(
        r#"{
            "classes": { "Doc": {} },
            "relationships": {
                "LINKS": {
                    "domain": "Doc",
                    "range": "Doc",
                    "by_source": {
                        "Historical": { "required_properties": ["archived_at"] }
                    },
                    "enforcement": "error"
                }
            }
        }"#,
    )
    .unwrap();
    g3.define_ontology(onto3).unwrap();
    write(&mut g3, "CREATE (:Doc {id: 1})-[:LINKS]->(:Doc {id: 2})");
    let err3 = write_err(&mut g3, "MATCH (d:Doc {id: 1}) SET d:Historical");
    assert!(
        err3.contains("archived_at") || err3.contains("LINKS"),
        "adding Historical label must re-judge outgoing edges under by_source: {err3}"
    );
}

#[test]
fn locked_schema_accepts_set_property_before_any_label_in_same_clause() {
    let mut g = DirGraph::new();
    let onto = ontology_from_json(
        r#"{
            "classes": {
                "Boat": {},
                "SailingVessel": {
                    "applies_to": "any_label",
                    "property_types": { "sail_area": "integer" }
                }
            }
        }"#,
    )
    .unwrap();
    g.define_ontology(onto).unwrap();
    write(&mut g, "CREATE (:Boat {id: 1})");
    g.schema_locked = true;

    // Property before secondary label in the same SET clause
    write(
        &mut g,
        "MATCH (b:Boat {id: 1}) SET b.sail_area = 100, b:SailingVessel",
    );
    let rows = read(&g, "MATCH (b:Boat {id: 1}) RETURN b.sail_area, labels(b)");
    assert_eq!(rows[0][0], Value::Int64(100));

    // Map mutation before secondary label in the same SET clause
    write(&mut g, "CREATE (:Boat {id: 2})");
    write(
        &mut g,
        "MATCH (b:Boat {id: 2}) SET b += {sail_area: 120}, b:SailingVessel",
    );
    let rows2 = read(&g, "MATCH (b:Boat {id: 2}) RETURN b.sail_area");
    assert_eq!(rows2[0][0], Value::Int64(120));

    // Unknown property is still rejected even when adding :SailingVessel
    let err = write_err(
        &mut g,
        "MATCH (b:Boat {id: 1}) SET b.unknown_prop = 1, b:SailingVessel",
    );
    assert!(
        err.contains("unknown_prop") || err.contains("schema"),
        "schema lock must still reject undeclared properties: {err}"
    );
}

#[test]
fn vacuum_after_reload_preserves_deleted_auto_id_monotonicity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vac_reload.kgl");
    let mut g = DirGraph::new();
    write(&mut g, "CREATE (:Item), (:Item)"); // ids 0 and 1
    write(&mut g, "MATCH (n:Item {id: 1}) DELETE n");
    let mut g = std::sync::Arc::new(g);
    save_graph(&mut g, path.to_str().unwrap()).unwrap();

    let mut reloaded = (*load_file(path.to_str().unwrap()).unwrap()).clone();
    reloaded.vacuum();
    write(&mut reloaded, "CREATE (:Item {tag: 'post_vac'})");
    let rows = read(&reloaded, "MATCH (n:Item {tag: 'post_vac'}) RETURN n.id");
    assert!(
        id_as_u32(&rows[0][0]) >= 2,
        "vacuum after reload must not re-mint deleted id 1, got {:?}",
        rows[0][0]
    );
}

//! Streaming hash aggregate.
//!
//! Builds per-group state inline as upstream rows arrive. Replaces the
//! materialize-then-bucket path in
//! [`super::super::CypherExecutor::execute_return_with_aggregation`]
//! for queries the planner-recognition function in [`super::pipeline`]
//! can absorb. Same I/O profile as the materialized path because we
//! preserve the NodeIndex-surrogate trick: group-key property reads are
//! deferred until the post-scan resolution pass, so the disk I/O is
//! O(distinct groups) rather than O(rows).
//!
//! # Supported aggregates
//! `count(*)`, `count(expr)`, `count(DISTINCT expr)`, and
//! `sum/avg/min/max[(DISTINCT) expr]`. The recognition function refuses
//! to build the streaming path for other aggregates (`collect`, `std`,
//! `variance`, `median`, `percentile_*`) or for items that are neither
//! pure variable / property access nor a single aggregate function call
//! — the materialized executor handles those as before.

use super::super::super::ast::{is_aggregate_expression, Expression, ReturnClause};
use super::super::super::result::{Bindings, ResultRow};
use super::super::helpers::{carry_group_bindings, grouping_variables, return_item_column_name};
use super::super::CypherExecutor;
use super::RowStream;
use crate::datatypes::values::Value;
use petgraph::graph::NodeIndex;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;

/// Surrogate key for a single grouping expression. Mirrors the
/// `GroupKeyPart` enum in `return_clause` so the streaming path
/// preserves the same per-group node-property read deduplication.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum GroupKeyPart {
    /// Bound-node property access — resolve later, once per (NodeIndex, slot).
    NodeProp(NodeIndex),
    /// Pre-evaluated value (anything that isn't a node-binding property
    /// access, or where the variable wasn't a node binding for this row).
    Resolved(Value),
}

/// Per-grouping-expression strategy chosen once before iterating rows.
enum GroupExprStrategy {
    NodeProp { variable: String },
    Eval,
}

impl GroupExprStrategy {
    fn for_expr(expr: &Expression) -> Self {
        if let Expression::PropertyAccess { variable, .. } = expr {
            Self::NodeProp {
                variable: variable.clone(),
            }
        } else {
            Self::Eval
        }
    }
}

/// What kind of aggregate the streaming path knows how to compute
/// inline. Anything else causes the recognition function to bail.
#[derive(Clone, Copy)]
enum AggKind {
    CountStar,
    Count,
    Sum,
    Avg,
    Min,
    Max,
}

/// Compiled aggregate spec — one per aggregate column in the RETURN/WITH.
pub(crate) struct AggSpec {
    kind: AggKind,
    /// Argument expression. `None` only for `count(*)`. Held as owned
    /// `Expression` so the caller can hand us folded forms without
    /// keeping its own copy alive.
    arg: Option<Expression>,
    /// True for `count(DISTINCT …)`, `sum(DISTINCT …)`, etc.
    distinct: bool,
    /// True when the argument is a node variable — enables the cheap
    /// NodeIndex-based DISTINCT path used by the materialized executor.
    arg_is_node_var: Option<String>,
    /// True when the argument is an edge variable — enables EdgeIndex DISTINCT.
    arg_is_edge_var: Option<String>,
}

/// Insertion-ordered value set backing a `DISTINCT` aggregate.
///
/// Order is load-bearing. The deduplicated values are folded into the
/// aggregate at `finalize` time, and folding them in *first-seen* order is
/// what makes a `sum(DISTINCT …)` over floats associate exactly as the
/// materialized path's row-order fold does. A bare `FxHashSet` would fold in
/// hash order.
#[derive(Default)]
struct DistinctValues {
    seen: FxHashSet<Value>,
    order: Vec<Value>,
}

impl DistinctValues {
    /// Returns true when `value` had not been seen before.
    fn insert(&mut self, value: Value) -> bool {
        let key = crate::graph::core::filtering::canonical_distinct_key(value.clone());
        if self.seen.insert(key) {
            self.order.push(value);
            true
        } else {
            false
        }
    }

    fn len(&self) -> usize {
        self.order.len()
    }
}

/// State kept per group per aggregate. The variants stay narrow so the
/// hot loop branches predictably; complex aggregates are out of scope
/// for the streaming path.
struct AggState {
    count: i64,
    sum: f64,
    integer_sum: crate::graph::core::numeric_sum::IntegerSum,
    sum_was_int: bool,
    sum_seen_value: bool,
    min: Option<Value>,
    max: Option<Value>,
    /// Populated only when the corresponding `AggSpec` has `distinct`.
    distinct_nodes: Option<FxHashSet<usize>>,
    distinct_edges: Option<FxHashSet<usize>>,
    distinct_values: Option<DistinctValues>,
}

impl AggState {
    /// A state with no DISTINCT sets — also the accumulator `finalize` folds
    /// a DISTINCT aggregate's deduplicated values through.
    fn plain() -> Self {
        AggState {
            count: 0,
            sum: 0.0,
            integer_sum: crate::graph::core::numeric_sum::IntegerSum::default(),
            sum_was_int: true,
            sum_seen_value: false,
            min: None,
            max: None,
            distinct_nodes: None,
            distinct_edges: None,
            distinct_values: None,
        }
    }

    fn new(spec: &AggSpec) -> Self {
        let mut state = Self::plain();
        if spec.distinct {
            state.distinct_nodes = Some(FxHashSet::default());
            state.distinct_edges = Some(FxHashSet::default());
            state.distinct_values = Some(DistinctValues::default());
        }
        state
    }

    /// Apply `value` to this state for `spec`. Caller has already
    /// resolved any DISTINCT skip-decision via `should_count`.
    fn record(&mut self, value: Option<Value>, spec: &AggSpec) {
        // count(*) takes no value — caller passes `None`. Other aggregates
        // skip nulls, matching the materialized executor.
        let val = match value {
            Some(v) if !matches!(v, Value::Null) => v,
            None if matches!(spec.kind, AggKind::CountStar) => {
                self.count += 1;
                return;
            }
            _ => return,
        };
        match spec.kind {
            AggKind::CountStar | AggKind::Count => {
                self.count += 1;
            }
            AggKind::Sum | AggKind::Avg => {
                if let Some(f) = value_to_f64(&val) {
                    self.sum += f;
                    if let Value::Int64(integer) = val {
                        self.integer_sum.add(integer);
                    }
                    self.count += 1;
                    self.sum_seen_value = true;
                    // `sum()` is integer-typed only when every numeric
                    // input was an `Int64` — UniqueId and other numeric
                    // variants force the result to Float64. The
                    // materialized (`sum_numeric_values`) and
                    // fused-scan accumulators apply the identical rule,
                    // so all three paths agree on the result shape.
                    if !matches!(val, Value::Int64(_)) {
                        self.sum_was_int = false;
                    }
                }
            }
            AggKind::Min => {
                self.min = Some(match self.min.take() {
                    None => val,
                    Some(current) => {
                        if cmp_lt(&val, &current) {
                            val
                        } else {
                            current
                        }
                    }
                });
            }
            AggKind::Max => {
                self.max = Some(match self.max.take() {
                    None => val,
                    Some(current) => {
                        if cmp_gt(&val, &current) {
                            val
                        } else {
                            current
                        }
                    }
                });
            }
        }
    }

    /// Produce the final `Value` for this state given its `spec`.
    ///
    /// A `DISTINCT` aggregate is computed *here*, from the deduplicated value
    /// set, and never from a running total: a total folded as each row arrived
    /// would add a repeated value again (`[1, 1, 2]` summing to 4, where the
    /// distinct sum is 3).
    fn finalize(&self, spec: &AggSpec) -> Result<Value, String> {
        match spec.kind {
            // `count(DISTINCT *)` is row-distinctness, not value-distinctness:
            // it never populated a set, so it stays on the running count.
            AggKind::CountStar => Ok(Value::Int64(self.count)),
            AggKind::Count if spec.distinct => {
                let n = self.distinct_nodes.as_ref().map(|s| s.len()).unwrap_or(0)
                    + self.distinct_edges.as_ref().map(|s| s.len()).unwrap_or(0)
                    + self.distinct_values.as_ref().map(|s| s.len()).unwrap_or(0);
                Ok(Value::Int64(n as i64))
            }
            AggKind::Sum | AggKind::Avg | AggKind::Min | AggKind::Max if spec.distinct => {
                let mut folded = AggState::plain();
                if let Some(values) = &self.distinct_values {
                    for value in &values.order {
                        folded.record(Some(value.clone()), spec);
                    }
                }
                folded.finalize_plain(spec.kind)
            }
            kind => self.finalize_plain(kind),
        }
    }

    /// `finalize` for a state that already holds the running totals — the
    /// non-DISTINCT case, and the fold of a DISTINCT aggregate's value set.
    fn finalize_plain(&self, kind: AggKind) -> Result<Value, String> {
        Ok(match kind {
            AggKind::CountStar | AggKind::Count => Value::Int64(self.count),
            AggKind::Sum => {
                if !self.sum_seen_value {
                    Value::Int64(0)
                } else if self.sum_was_int {
                    Value::Int64(self.integer_sum.finish()?)
                } else {
                    Value::Float64(self.sum)
                }
            }
            AggKind::Avg => {
                if self.count == 0 {
                    Value::Null
                } else {
                    Value::Float64(self.sum / self.count as f64)
                }
            }
            AggKind::Min => self.min.clone().unwrap_or(Value::Null),
            AggKind::Max => self.max.clone().unwrap_or(Value::Null),
        })
    }
}

/// Per-surrogate-group entry: parallel `Vec`s sized by the number of
/// aggregate specs.
struct GroupAcc {
    states: Vec<AggState>,
    /// Bindings-only row holding the first input row's node/edge/path
    /// bindings for the variables the grouping keys read. Preserved on the
    /// output row so a trailing ORDER BY and downstream MATCH/OPTIONAL MATCH
    /// clauses can still resolve those variables (matches the materialized
    /// behavior in `execute_return_with_aggregation`).
    carried: ResultRow,
}

impl GroupAcc {
    fn new(specs: &[AggSpec]) -> Self {
        GroupAcc {
            states: specs.iter().map(AggState::new).collect(),
            carried: ResultRow::new(),
        }
    }
}

/// Recognition / construction errors. The pipeline builder converts these
/// into a `None` (bail to materialized executor) rather than propagating.
#[derive(Debug)]
pub enum AggregateBail {
    /// Saw an aggregate expression the streaming path doesn't know how
    /// to compute inline (e.g. `collect`, `std`, arithmetic on aggregates).
    UnsupportedAggregate,
    /// Saw a non-aggregate item that isn't a pure variable / property
    /// access — the materialized path handles arbitrary scalar
    /// projection but the streaming path keeps things simple.
    UnsupportedItem,
}

/// `(group_indices, agg_indices, specs)` produced by
/// [`try_compile_specs`]. Parallel arrays — `group_indices[k]` /
/// `agg_indices[k]` index into `return_clause.items`; `specs[k]`
/// describes the aggregate at `agg_indices[k]`.
pub(crate) type CompiledSpecs = (Vec<usize>, Vec<usize>, Vec<AggSpec>);

/// Attempt to compile a return-clause shape into an [`AggSpec`] vector.
/// Returns `Err(AggregateBail::…)` if any item is outside the streaming
/// path's reach, in which case the caller must fall back to the
/// materialized executor.
pub fn try_compile_specs(return_clause: &ReturnClause) -> Result<CompiledSpecs, AggregateBail> {
    let mut group_indices = Vec::new();
    let mut agg_indices = Vec::new();
    let mut specs = Vec::new();

    for (i, item) in return_clause.items.iter().enumerate() {
        if is_aggregate_expression(&item.expression) {
            let spec = compile_agg(&item.expression)?;
            agg_indices.push(i);
            specs.push(spec);
        } else {
            // Non-aggregate items in a streaming aggregate must resolve
            // to a value the surrogate-key trick can recover from a
            // bound row. Variables and property accesses qualify;
            // arithmetic and function calls do not.
            match &item.expression {
                Expression::Variable(_) | Expression::PropertyAccess { .. } => {
                    group_indices.push(i);
                }
                _ => return Err(AggregateBail::UnsupportedItem),
            }
        }
    }

    Ok((group_indices, agg_indices, specs))
}

fn compile_agg(expr: &Expression) -> Result<AggSpec, AggregateBail> {
    let (name, args, distinct) = match expr {
        Expression::FunctionCall {
            name,
            args,
            distinct,
        } => (name.as_str(), args, *distinct),
        _ => return Err(AggregateBail::UnsupportedAggregate),
    };

    let kind = match name {
        "count" => {
            if args.len() == 1 && matches!(args[0], Expression::Star) {
                AggKind::CountStar
            } else {
                AggKind::Count
            }
        }
        "sum" => AggKind::Sum,
        "avg" | "mean" | "average" => AggKind::Avg,
        "min" => AggKind::Min,
        "max" => AggKind::Max,
        _ => return Err(AggregateBail::UnsupportedAggregate),
    };

    let arg = if matches!(kind, AggKind::CountStar) {
        None
    } else if args.len() == 1 {
        Some(args[0].clone())
    } else {
        return Err(AggregateBail::UnsupportedAggregate);
    };

    let arg_is_node_var = arg.as_ref().and_then(|a| match a {
        Expression::Variable(v) => Some(v.clone()),
        _ => None,
    });

    Ok(AggSpec {
        kind,
        arg,
        distinct,
        arg_is_node_var,
        arg_is_edge_var: None,
    })
}

/// Apply the streaming aggregate to `upstream`, returning a new
/// `RowStream` whose iterator yields one row per group (post-DISTINCT,
/// if any).
pub fn apply<'q>(
    executor: &'q CypherExecutor<'q>,
    upstream: RowStream<'q>,
    return_clause: &ReturnClause,
    group_indices: &[usize],
    agg_indices: &[usize],
    specs: &[AggSpec],
) -> Result<RowStream<'q>, String> {
    // Pre-fold group key expressions once; cuts per-row constant evaluation.
    let folded_group_exprs: Vec<Expression> = group_indices
        .iter()
        .map(|&i| executor.fold_constants_expr(&return_clause.items[i].expression))
        .collect();

    let strategies: Vec<GroupExprStrategy> = folded_group_exprs
        .iter()
        .map(GroupExprStrategy::for_expr)
        .collect();

    // Pre-fold aggregate argument expressions too.
    let folded_args: Vec<Option<Expression>> = specs
        .iter()
        .map(|s| s.arg.as_ref().map(|e| executor.fold_constants_expr(e)))
        .collect();

    // Single pass over the upstream iterator. A grouping key that reads a
    // node property is keyed by the node (`GroupKeyPart::NodeProp`) so the
    // property is read once per distinct node, not once per row. The first row
    // of a node resolves it to its value and joins the group for that value, so
    // every row folds straight into its final group in row order: a float
    // `sum`/`avg` associates exactly as the materialized path's row-order fold
    // does, which merging per-node partial sums afterwards would not.
    let mut groups: Vec<(Vec<Value>, GroupAcc)> = Vec::new();
    let mut group_index_map: FxHashMap<Vec<Value>, usize> = FxHashMap::default();
    let mut surrogate_index: FxHashMap<Vec<GroupKeyPart>, usize> = FxHashMap::default();
    let mut resolved_node_props: HashMap<(NodeIndex, usize), Value> = HashMap::new();

    // Variables the grouping keys read — copied forward from the first row of
    // each group so a trailing ORDER BY / downstream MATCH can still resolve
    // them. Shared with the materialized and fused-OPTIONAL paths so all three
    // agree on what survives aggregation.
    let carried_vars = grouping_variables(&return_clause.items);

    // `push_limit_into_aggregate`'s group cap, the streaming half of the one in
    // `aggregation::materialized` — freeze the group set at N and drop later
    // rows that would open an N+1th group; rows for kept groups keep feeding
    // their aggregates. The planner pass declines on ORDER BY / DISTINCT /
    // HAVING / `WITH … WHERE`, and the trailing LIMIT clause still runs behind
    // this, so the cap only removes work the LIMIT was going to discard.
    //
    // The `NodeProp` guard is the same one the materialized path carries and is
    // not an optimisation detail: a surrogate keyed by `NodeIndex` can have any
    // number of distinct entries resolving to one property value, so capping
    // the surrogate set would drop rows belonging to groups already collected
    // and undercount them. Only when every group key resolves inline are the
    // surrogate set and the resolved set in bijection.
    let surrogate_cap = return_clause.group_limit_hint.filter(|_| {
        !strategies
            .iter()
            .any(|s| matches!(s, GroupExprStrategy::NodeProp { .. }))
    });

    for (row_count, row_result) in upstream.enumerate() {
        let row = row_result?;
        executor.check_interrupt_periodic(row_count)?;

        // Group-key errors propagate — same contract as the materialized
        // path (`execute_return_with_aggregation`): null keys arrive as
        // Ok(Null); an Err (missing parameter, overflow, …) aborts the query.
        let key_parts: Vec<GroupKeyPart> = strategies
            .iter()
            .zip(folded_group_exprs.iter())
            .map(|(strategy, expr)| {
                Ok(match strategy {
                    GroupExprStrategy::NodeProp { variable } => {
                        if let Some(&idx) = row.node_bindings.get(variable) {
                            GroupKeyPart::NodeProp(idx)
                        } else {
                            GroupKeyPart::Resolved(executor.evaluate_expression(expr, &row)?)
                        }
                    }
                    GroupExprStrategy::Eval => {
                        GroupKeyPart::Resolved(executor.evaluate_expression(expr, &row)?)
                    }
                })
            })
            .collect::<Result<_, String>>()?;

        let lookup_parts = canonical_surrogate_key(&key_parts);
        let group_idx = match surrogate_index.get(&*lookup_parts) {
            Some(&idx) => idx,
            None => {
                if let Some(cap) = surrogate_cap {
                    if groups.len() >= cap {
                        continue;
                    }
                }
                let resolved = resolve_group_key_parts(
                    &key_parts,
                    &mut resolved_node_props,
                    executor,
                    &folded_group_exprs,
                );
                let hash_key =
                    crate::graph::core::filtering::canonical_distinct_keys_slice(&resolved);
                let idx = match group_index_map.get(&*hash_key) {
                    Some(&idx) => idx,
                    None => {
                        let idx = groups.len();
                        let mut acc = GroupAcc::new(specs);
                        carry_group_bindings(&carried_vars, &row, &mut acc.carried);
                        group_index_map.insert(hash_key.into_owned(), idx);
                        groups.push((resolved, acc));
                        idx
                    }
                };
                surrogate_index.insert(lookup_parts.into_owned(), idx);
                idx
            }
        };

        // Update each aggregate's state for this row.
        let acc = &mut groups[group_idx].1;
        for (ai, spec) in specs.iter().enumerate() {
            update_agg_state(
                &mut acc.states[ai],
                spec,
                folded_args[ai].as_ref(),
                &row,
                executor,
            )?;
        }
    }

    // Build output rows.
    let columns: Vec<String> = return_clause
        .items
        .iter()
        .map(return_item_column_name)
        .collect();

    let mut output_rows: Vec<ResultRow> = Vec::with_capacity(groups.len());
    for (group_idx, (resolved_keys, acc)) in groups.iter().enumerate() {
        executor.check_interrupt_periodic(group_idx)?;
        let mut projected = Bindings::with_capacity(return_clause.items.len());

        for (ki, &item_idx) in group_indices.iter().enumerate() {
            let key = return_item_column_name(&return_clause.items[item_idx]);
            projected.insert(key, resolved_keys[ki].clone());
        }
        for (ai, spec) in specs.iter().enumerate() {
            let key = return_item_column_name(&return_clause.items[agg_indices[ai]]);
            projected.insert(key, acc.states[ai].finalize(spec)?);
        }

        let mut row = ResultRow::from_projected(projected);
        carry_group_bindings(&carried_vars, &acc.carried, &mut row);
        output_rows.push(row);
    }

    // Empty-set aggregation: no rows seen, no group keys -> emit the
    // identity row (count = 0, sum = 0, min/max/avg = Null). Matches
    // materialized behavior at execute_return_with_aggregation:209-220.
    if output_rows.is_empty() && group_indices.is_empty() {
        let mut projected = Bindings::with_capacity(return_clause.items.len());
        for (ai, spec) in specs.iter().enumerate() {
            let key = return_item_column_name(&return_clause.items[agg_indices[ai]]);
            let empty_state = AggState::new(spec);
            projected.insert(key, empty_state.finalize(spec)?);
        }
        output_rows.push(ResultRow::from_projected(projected));
    }

    // DISTINCT post-filter on projected columns. Mirrors materialized
    // path's DISTINCT step in `execute_return_with_aggregation`.
    if return_clause.distinct {
        let mut seen: FxHashSet<Vec<Value>> = FxHashSet::default();
        output_rows.retain(|row| {
            let key: Vec<Value> = columns
                .iter()
                .map(|c| {
                    crate::graph::core::filtering::canonical_distinct_key(
                        row.projected.get(c).cloned().unwrap_or(Value::Null),
                    )
                })
                .collect();
            seen.insert(key)
        });
    }

    Ok(RowStream::from_vec(output_rows, columns))
}

/// Fold one row into an aggregate's running state. Argument-evaluation
/// errors propagate (missing parameter, overflow, …) — matching the
/// materialized path's `evaluate_aggregate_with_rows`; a null argument is
/// Ok(Null) and simply doesn't contribute.
fn update_agg_state(
    state: &mut AggState,
    spec: &AggSpec,
    folded_arg: Option<&Expression>,
    row: &ResultRow,
    executor: &CypherExecutor<'_>,
) -> Result<(), String> {
    if matches!(spec.kind, AggKind::CountStar) {
        state.record(None, spec);
        return Ok(());
    }
    let expr = match folded_arg {
        Some(e) => e,
        None => return Ok(()),
    };

    if spec.distinct {
        // DISTINCT path. NodeIndex/EdgeIndex hashing avoids
        // materializing string forms of node bindings (matches
        // `evaluate_aggregate_with_rows` count(DISTINCT) at
        // return_clause.rs:441-466).
        if let Some(var_name) = &spec.arg_is_node_var {
            if let Some(&idx) = row.node_bindings.get(var_name) {
                let key = idx.index();
                let dn = state.distinct_nodes.get_or_insert_with(FxHashSet::default);
                if !dn.insert(key) {
                    return Ok(());
                }
                // Treat as non-null; record drives the aggregate kind logic.
                let val = match spec.kind {
                    AggKind::Count => Value::Boolean(true), // count() inc; record skips Null
                    _ => return Ok(()), // other aggregates with DISTINCT-on-node are unusual; skip
                };
                state.record(Some(val), spec);
                return Ok(());
            }
        }
        if let Some(var_name) = &spec.arg_is_edge_var {
            if let Some(eb) = row.edge_bindings.get(var_name) {
                let key = eb.edge_index.index();
                let de = state.distinct_edges.get_or_insert_with(FxHashSet::default);
                if !de.insert(key) {
                    return Ok(());
                }
                state.record(Some(Value::Boolean(true)), spec);
                return Ok(());
            }
        }
        let val = executor.evaluate_expression(expr, row)?;
        if matches!(val, Value::Null) {
            return Ok(());
        }
        // Dedup only — `finalize` folds the set. See its doc comment for why
        // recording here is wrong.
        let dv = state
            .distinct_values
            .get_or_insert_with(DistinctValues::default);
        dv.insert(val);
    } else {
        // `count(var)` over a matched node, relationship or path counts the
        // row: a binding is never null, and evaluating the variable would
        // materialise the whole element only to discard it.
        if matches!(spec.kind, AggKind::Count) && is_matched_binding(expr, row) {
            state.count += 1;
            return Ok(());
        }
        let val = executor.evaluate_expression(expr, row)?;
        state.record(Some(val), spec);
    }
    Ok(())
}

/// Whether `expr` is a variable that `row` binds to a node, relationship or
/// path and does not shadow with a projected value (projections win in
/// variable evaluation, and may be null).
fn is_matched_binding(expr: &Expression, row: &ResultRow) -> bool {
    let Expression::Variable(name) = expr else {
        return false;
    };
    row.projected.get(name).is_none()
        && (row.node_bindings.contains_key(name)
            || row.edge_bindings.contains_key(name)
            || row.path_bindings.contains_key(name))
}

// ---- Local helpers ---------------------------------------------------------

fn canonical_surrogate_key(parts: &[GroupKeyPart]) -> std::borrow::Cow<'_, [GroupKeyPart]> {
    let needs_canon = parts.iter().any(|p| match p {
        GroupKeyPart::Resolved(v) => crate::graph::core::filtering::contains_unique_id(v),
        GroupKeyPart::NodeProp(_) => false,
    });
    if !needs_canon {
        return std::borrow::Cow::Borrowed(parts);
    }
    std::borrow::Cow::Owned(
        parts
            .iter()
            .map(|p| match p {
                GroupKeyPart::NodeProp(idx) => GroupKeyPart::NodeProp(*idx),
                GroupKeyPart::Resolved(v) => GroupKeyPart::Resolved(
                    crate::graph::core::filtering::canonical_distinct_key(v.clone()),
                ),
            })
            .collect(),
    )
}

fn resolve_group_key_parts(
    key_parts: &[GroupKeyPart],
    resolved_node_props: &mut HashMap<(petgraph::graph::NodeIndex, usize), Value>,
    executor: &CypherExecutor<'_>,
    folded_group_exprs: &[Expression],
) -> Vec<Value> {
    key_parts
        .iter()
        .enumerate()
        .map(|(slot, part)| match part {
            GroupKeyPart::NodeProp(idx) => resolved_node_props
                .entry((*idx, slot))
                .or_insert_with(|| {
                    executor.resolve_node_prop_for_group(*idx, &folded_group_exprs[slot])
                })
                .clone(),
            GroupKeyPart::Resolved(v) => v.clone(),
        })
        .collect()
}

/// Permissive `Value -> f64` coercion mirroring `helpers::value_to_f64`.
/// Defined locally to keep this module independent of the helpers module's
/// fold/eval cycle, but kept narrow on purpose — only types the inline
/// aggregates accept.
fn value_to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Int64(i) => Some(*i as f64),
        Value::Float64(f) => Some(*f),
        Value::UniqueId(u) => Some(*u as f64),
        Value::Boolean(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// `min`/`max` rank candidates through the same **total** order as `ORDER BY`
/// ([`crate::graph::core::filtering::total_order`]). With the partial
/// `compare_values` a candidate of a different type than the incumbent was
/// neither `Less` nor `Greater`, so it was silently rejected and the answer
/// depended on which row arrived first.
fn cmp_lt(a: &Value, b: &Value) -> bool {
    crate::graph::core::filtering::total_order(a, b) == std::cmp::Ordering::Less
}

fn cmp_gt(a: &Value, b: &Value) -> bool {
    crate::graph::core::filtering::total_order(a, b) == std::cmp::Ordering::Greater
}

/// One output group of the fused OPTIONAL-MATCH aggregate: the evaluated
/// group-key tuple, the running counts over every driving row that hashed to
/// it, and the index of the first such row (bindings + non-count expression
/// context).
struct GroupedOptionalCount {
    key_values: Vec<Value>,
    /// `count(*)`: every driving row contributes at least one expanded row.
    star_count: i64,
    /// `count(var)` over an OPTIONAL-bound variable: null padding counts zero.
    match_count: i64,
    first_row: usize,
}

impl<'a> CypherExecutor<'a> {
    /// Fused OPTIONAL MATCH + WITH count() execution.
    /// Instead of expanding each input row into N matched rows then aggregating,
    /// count compatible matches directly per input row — O(N×degree) with zero
    /// intermediate row allocation.
    pub(super) fn execute_fused_optional_match_aggregate(
        &self,
        match_clause: &MatchClause,
        with_clause: &WithClause,
        existing: ResultSet,
    ) -> Result<ResultSet, String> {
        if existing.rows.is_empty() {
            return Ok(existing);
        }

        // Items split into three buckets:
        // - group keys (Variable / PropertyAccess on pre-OPTIONAL var)
        // - pure count aggregates (`count(rp)` directly)
        // - derived expressions whose only aggregates are count() — e.g.
        //   `total - count(rp) AS cultural` (substituted below, at the same
        //   per-row cost as the pure-count path).
        let mut group_key_indices = Vec::new();
        let mut count_items: Vec<(usize, &ReturnItem)> = Vec::new();
        let mut derived_items: Vec<(usize, &ReturnItem)> = Vec::new();

        for (i, item) in with_clause.items.iter().enumerate() {
            if is_aggregate_expression(&item.expression) {
                if matches!(
                    &item.expression,
                    Expression::FunctionCall { name, .. } if name == "count"
                ) {
                    count_items.push((i, item));
                } else {
                    derived_items.push((i, item));
                }
            } else {
                group_key_indices.push(i);
            }
        }

        let carried_vars = grouping_variables(&with_clause.items);

        // Aggregate per group key, not per driving row. The counts below are
        // computed per driving row, but two driving rows that evaluate to the
        // same group key are ONE output row whose counts are the sum — a
        // per-row emission returned `n.city` twice with its partial counts
        // whenever two nodes shared a city, and the same for any driving MATCH
        // that repeats a node. `groups` keeps first-seen order (the order the
        // materialized aggregation emits) and remembers the first row of each
        // group, which supplies the carried bindings and the non-count part of
        // a derived expression.
        let mut groups: Vec<GroupedOptionalCount> = Vec::new();
        let mut group_index: FxHashMap<Vec<Value>, usize> = FxHashMap::default();
        let mut key_scratch: Vec<Value> = Vec::with_capacity(group_key_indices.len());

        let counters: Vec<GroupCounter> = match_clause
            .patterns
            .iter()
            .map(|_| GroupCounter::default())
            .collect();
        for (scan_count, row) in existing.rows.iter().enumerate() {
            if scan_count.is_multiple_of(2048) {
                self.check_deadline()?;
            }
            let mut match_count: i64 = 0;

            for (pattern, counter) in match_clause.patterns.iter().zip(&counters) {
                // Fast-path: direct edge traversal when one end is pre-bound
                let fast_count = if self.incident_scan_respects_bindings(pattern, row) {
                    counter.count(self, pattern, &row.node_bindings)?
                } else {
                    None
                };
                if let Some(fast_count) = fast_count {
                    match_count += fast_count;
                } else {
                    // Fusing the count away does not stop the expansion
                    // from materializing: this branch holds the whole match
                    // vector for one driving row before counting it, and
                    // unlike the group-key scans below it is reachable with a
                    // variable-length edge.
                    let resolved = self.resolve_pattern_vars(pattern, row)?;
                    let matches = self
                        .materializing_executor(
                            None,
                            &row.node_bindings,
                            "OPTIONAL MATCH count expansion",
                        )
                        .execute(&resolved)?;

                    for m in &matches {
                        if self.bindings_compatible(row, m) {
                            match_count += 1;
                        }
                    }
                }
            }

            // OPTIONAL MATCH semantics: an upstream row with zero pattern
            // matches still emits one null-padded row, so `count(*)` is
            // max(match_count, 1), while `count(var)` — over a variable
            // bound only by this OPTIONAL MATCH — counts non-null bindings,
            // which is exactly match_count.
            let star_count = match_count.max(1);

            key_scratch.clear();
            for &idx in &group_key_indices {
                let item = &with_clause.items[idx];
                key_scratch.push(self.evaluate_expression(&item.expression, row)?);
            }

            let lookup_key =
                crate::graph::core::filtering::canonical_distinct_keys_slice(&key_scratch);
            match group_index.get(&*lookup_key) {
                Some(&gi) => {
                    groups[gi].star_count += star_count;
                    groups[gi].match_count += match_count;
                }
                None => {
                    let owned_key = lookup_key.into_owned();
                    group_index.insert(owned_key, groups.len());
                    groups.push(GroupedOptionalCount {
                        key_values: std::mem::take(&mut key_scratch),
                        star_count,
                        match_count,
                        first_row: scan_count,
                    });
                }
            }
        }

        let mut result_rows = Vec::with_capacity(groups.len());
        for group in &groups {
            let row = &existing.rows[group.first_row];
            let mut projected = Bindings::with_capacity(
                group_key_indices.len() + count_items.len() + derived_items.len(),
            );

            for (ki, &idx) in group_key_indices.iter().enumerate() {
                let key = return_item_column_name(&with_clause.items[idx]);
                projected.insert(key, group.key_values[ki].clone());
            }

            // Derived expressions with embedded count() — substitute the
            // group's count into every count(...) sub-tree, then run
            // through the standard expression evaluator. The row's
            // projected bindings (e.g. `total` from a prior WITH) are
            // already in scope.
            for &(_, item) in &derived_items {
                let key = return_item_column_name(item);
                let substituted = substitute_count_with_value(
                    &item.expression,
                    group.star_count,
                    group.match_count,
                );
                let val = self.evaluate_expression(&substituted, row)?;
                projected.insert(key, val);
            }

            for &(_, item) in &count_items {
                let key = return_item_column_name(item);
                let value = match &item.expression {
                    Expression::FunctionCall { args, .. } if count_call_is_star(args) => {
                        group.star_count
                    }
                    _ => group.match_count,
                };
                projected.insert(key, Value::Int64(value));
            }

            // Preserve bindings for every variable the grouping keys read (see
            // `helpers::carry_group_bindings`): narrowing the carry-over to
            // bare-variable keys made `ORDER BY t.priority` differ between the
            // OPTIONAL and non-OPTIONAL spellings of the same query.
            let mut new_row = ResultRow::from_projected(projected);
            carry_group_bindings(&carried_vars, row, &mut new_row);

            result_rows.push(new_row);
        }

        // Output columns come from this fused operator's own
        // WITH/RETURN items, not the upstream's. Earlier code
        // re-used `existing.columns`, which silently inherited the
        // pre-OPTIONAL columns and dropped the post-OPTIONAL ones —
        // visible as `KeyError` in Python clients reading by name.
        let columns: Vec<String> = with_clause
            .items
            .iter()
            .map(return_item_column_name)
            .collect();
        let mut result = ResultSet {
            rows: result_rows,
            columns,
            lazy_return_items: None,
        };

        // Apply optional WHERE on the aggregated rows (e.g. WHERE cnt > 3)
        if let Some(ref where_clause) = with_clause.where_clause {
            result = self.execute_where(where_clause, result)?;
        }

        Ok(result)
    }

    /// Count all matches for a simple one- or two-hop pattern without
    /// materializing a `ResultRow` per path. The planner admits only a lone,
    /// non-distinct `count(*)` and patterns supported by the existing exact
    /// per-endpoint counters.
    fn execute_fused_global_pattern_count(
        &self,
        pattern: &crate::graph::core::pattern_matching::Pattern,
        return_clause: &ReturnClause,
    ) -> Result<ResultSet, String> {
        let last_elem_idx = pattern.elements.len() - 1;
        let first_var = match &pattern.elements[0] {
            PatternElement::Node(np) => np.variable.as_ref(),
            _ => None,
        };
        let last_var = match &pattern.elements[last_elem_idx] {
            PatternElement::Node(np) => np.variable.as_ref(),
            _ => None,
        };
        let (group_elem_idx, group_var) = if let Some(var) = first_var {
            (0, var)
        } else if let Some(var) = last_var {
            (last_elem_idx, var)
        } else {
            return Err("FusedMatchReturnAggregate: count pattern has no endpoint variable".into());
        };

        let group_only_pattern = crate::graph::core::pattern_matching::Pattern {
            elements: vec![pattern.elements[group_elem_idx].clone()],
        };
        let executor = self.pattern_executor(None, None);
        let group_matches = executor.execute(&group_only_pattern)?;
        let mut total = 0i64;

        for (scan_count, matched) in group_matches.iter().enumerate() {
            if scan_count.is_multiple_of(2048) {
                self.check_deadline()?;
            }
            let Some(node_idx) = matched.bindings.iter().find_map(|(name, binding)| {
                if name != group_var {
                    return None;
                }
                match binding {
                    MatchBinding::Node { index, .. } | MatchBinding::NodeRef(index) => Some(*index),
                    _ => None,
                }
            }) else {
                continue;
            };

            let count = if pattern.elements.len() == 5 {
                if group_elem_idx == 0 {
                    self.count_two_hop_pattern(pattern, node_idx)?
                } else {
                    self.count_two_hop_pattern_reverse(pattern, node_idx)?
                }
            } else {
                let mut bindings = Bindings::with_capacity(1);
                bindings.insert(group_var.clone(), node_idx);
                self.try_count_simple_pattern(pattern, &bindings)?.ok_or(
                    "FusedMatchReturnAggregate: unsupported count-only pattern",
                )?
            };
            total = total
                .checked_add(count)
                .ok_or("count(*) overflow while executing fused pattern count")?;
        }

        self.budget
            .check_work(usize::try_from(total).unwrap_or(usize::MAX), "fused pattern count")?;
        let item = &return_clause.items[0];
        let column = return_item_column_name(item);
        let mut projected = Bindings::with_capacity(1);
        projected.insert(column.clone(), Value::Int64(total));
        Ok(ResultSet {
            rows: vec![ResultRow::from_projected(projected)],
            columns: vec![column],
            lazy_return_items: None,
        })
    }

    /// Fused MATCH + RETURN with count() aggregation.
    /// Instead of materializing all (node, edge, node) rows and then grouping,
    /// match only the first-pattern nodes (group keys) and count edges directly.
    pub(super) fn execute_fused_match_return_aggregate(
        &self,
        match_clause: &MatchClause,
        return_clause: &ReturnClause,
        top_k: &Option<(usize, bool, usize)>,
        candidate_emit: &Option<(usize, bool, usize)>,
        distinct_count: bool,
        _existing: ResultSet,
    ) -> Result<ResultSet, String> {
        // The MATCH must have exactly 1 pattern with 3 or 5 elements (validated by planner)
        let pattern = &match_clause.patterns[0];
        if return_clause
            .items
            .iter()
            .all(|item| is_aggregate_expression(&item.expression))
        {
            return self.execute_fused_global_pattern_count(pattern, return_clause);
        }

        let FusedAggregateShape {
            group_var,
            group_elem_idx,
            group_key_indices,
            count_indices,
        } = fused_aggregate_shape(pattern, return_clause)?;
        let last_elem_idx = pattern.elements.len() - 1;

        let extract_node_idx = |m: &crate::graph::core::pattern_matching::PatternMatch| -> Option<petgraph::graph::NodeIndex> {
            m.bindings.iter().find_map(|(name, binding)| {
                if name == group_var {
                    match binding {
                        MatchBinding::Node { index, .. } => Some(*index),
                        MatchBinding::NodeRef(index) => Some(*index),
                        _ => None,
                    }
                } else {
                    None
                }
            })
        };
        let group_counter = GroupCounter::default();
        // Counts edges, or distinct peers when `distinct_count` is set.
        // Returns Result so a deadline surfaced by the inner counters
        // propagates through the surrounding heap/loop and ends the query.
        let count_for_node = |node_idx: petgraph::graph::NodeIndex| -> Result<i64, String> {
            if pattern.elements.len() == 5 {
                // 5-element patterns aren't supported with DISTINCT yet; the
                // planner restricts `distinct_count` to 3-element patterns,
                // so this branch is non-distinct only.
                if group_elem_idx == 0 {
                    self.count_two_hop_pattern(pattern, node_idx)
                } else {
                    self.count_two_hop_pattern_reverse(pattern, node_idx)
                }
            } else {
                let mut bindings_for_count = Bindings::with_capacity(1);
                bindings_for_count.insert(group_var.to_string(), node_idx);
                if distinct_count {
                    Ok(self
                        .try_count_distinct_peers(pattern, &bindings_for_count)?
                        .unwrap_or(0))
                } else {
                    Ok(group_counter
                        .count(self, pattern, &bindings_for_count)?
                        .unwrap_or(0))
                }
            }
        };

        let build_row =
            |node_idx: petgraph::graph::NodeIndex, match_count: i64| -> Result<ResultRow, String> {
                let mut tmp_row = ResultRow::new();
                tmp_row
                    .node_bindings
                    .insert(group_var.to_string(), node_idx);

                let mut projected = Bindings::with_capacity(return_clause.items.len());
                for &idx in &group_key_indices {
                    let item = &return_clause.items[idx];
                    let key = return_item_column_name(item);
                    let val = self.evaluate_expression(&item.expression, &tmp_row)?;
                    projected.insert(key, val);
                }
                for &idx in &count_indices {
                    let item = &return_clause.items[idx];
                    let key = return_item_column_name(item);
                    projected.insert(key, Value::Int64(match_count));
                }
                let mut new_row = ResultRow::from_projected(projected);
                new_row
                    .node_bindings
                    .insert(group_var.to_string(), node_idx);
                Ok(new_row)
            };

        let property_grouping = group_key_indices.iter().all(|&idx| {
            matches!(
                return_clause.items[idx].expression,
                Expression::PropertyAccess { .. }
            )
        });

        // Property grouping cannot accumulate by NodeIndex: two distinct
        // endpoints with the same property value (including missing values,
        // which resolve to NULL) form one Cypher group. Count each matching
        // endpoint without materialising edge rows, resolve its key tuple
        // once, and merge the additive counts by Value before top-K.
        let result_rows = if property_grouping {
            let group_candidate_count = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(node) => node
                    .node_type
                    .as_deref()
                    .and_then(|node_type| self.graph.type_indices.get(node_type))
                    .map_or_else(|| self.graph.graph.node_count(), |nodes| nodes.len()),
                _ => 0,
            };
            // Peer-count aggregation removes one adjacency lookup per
            // candidate. Use it only once candidate
            // cardinality is material relative to graph size; small registry
            // types are much faster through direct degree probes.
            let peer_counts_worthwhile = group_candidate_count.saturating_mul(100)
                >= self.graph.graph.edge_count();
            // Heap backends cache these counts by relationship type after the
            // first scan. Exactness requires either an unconstrained opposite
            // endpoint or schema metadata proving its primary label for every
            // edge of this type. More complex endpoint/relationship predicates
            // bail to the node-centric counter below.
            let peer_counts = self.fused_peer_counts(
                pattern,
                group_elem_idx,
                distinct_count,
                peer_counts_worthwhile,
            )?;

            // A plain typed endpoint already has an exact node list. Reading
            // that list directly avoids allocating one PatternMatch plus a
            // String binding for every candidate before aggregation.
            let direct_group_nodes = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(node)
                    if !node.multi_label_constrained()
                        && node.properties.as_ref().is_none_or(|props| props.is_empty()) =>
                {
                    node.node_type
                        .as_deref()
                        .and_then(|node_type| self.graph.type_indices.get(node_type))
                        .map(|nodes| self.filtered_nodes(nodes.iter()))
                }
                _ => None,
            };
            let group_matches = if direct_group_nodes.is_none() {
                let group_only_pattern = crate::graph::core::pattern_matching::Pattern {
                    elements: vec![pattern.elements[group_elem_idx].clone()],
                };
                let executor =
                    self.pattern_executor(None, None);
                Some(executor.execute(&group_only_pattern)?)
            } else {
                None
            };
            let group_node_indices = direct_group_nodes.unwrap_or_else(|| {
                group_matches
                    .as_ref()
                    .expect("fallback group matches built")
                    .iter()
                    .filter_map(&extract_node_idx)
                    .collect()
            });

            let group_node_type = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(node) => node.node_type.as_deref(),
                _ => None,
            };
            // A typed group has one alias table for every candidate. Resolve
            // aliases once here instead of repeating two String-keyed lookups
            // for every peer (notably `name` on Keyword/Judge/Function). The
            // interned key is hoisted with them: every group property read
            // re-hashed its own name once per row otherwise.
            let direct_group_properties: Vec<(String, InternedKey, bool)> = group_key_indices
                .iter()
                .map(|&idx| match &return_clause.items[idx].expression {
                    Expression::PropertyAccess { property, .. } => {
                        let (resolved, pre_resolved) = match group_node_type {
                            Some(node_type) => {
                                (self.graph.resolve_alias(node_type, property).to_string(), true)
                            }
                            None => (property.clone(), false),
                        };
                        let key = InternedKey::from_str(&resolved);
                        (resolved, key, pre_resolved)
                    }
                    _ => unreachable!("property_grouping checked every group expression"),
                })
                .collect();

            // (resolved group values, representative node, merged count)
            let mut groups: Vec<(Vec<Value>, petgraph::graph::NodeIndex, i64)> = Vec::new();
            let mut group_index: FxHashMap<Vec<Value>, usize> = FxHashMap::default();
            // Scanned rows outnumber groups by orders of magnitude in the shape
            // this path exists for, so the key is built into a reused buffer and
            // only cloned when it opens a new group.
            let mut key_scratch: Vec<Value> = Vec::with_capacity(group_key_indices.len());
            // One store handle per node type instead of one probe per row:
            // `node_view` re-resolves the backend's per-type map every call, and
            // a grouped scan calls it once per candidate.
            let mut store_memo: Option<(InternedKey, Option<&Arc<ColumnStore>>)> = None;
            let mut eval_row = ResultRow::new();
            eval_row
                .node_bindings
                .insert(group_var.to_string(), petgraph::graph::NodeIndex::new(0));

            for (scan_count, node_idx) in group_node_indices.into_iter().enumerate() {
                if scan_count.is_multiple_of(2048) {
                    self.check_deadline()?;
                }
                let match_count = if let Some(counts) = &peer_counts {
                    counts.get(&(node_idx.index() as u32)).copied().unwrap_or(0)
                } else {
                    count_for_node(node_idx)?
                };
                if match_count == 0 {
                    continue;
                }
                key_scratch.clear();
                if !self.graph.graph.is_disk() {
                    let node = self.graph.graph.node_weight(node_idx).map(|data| {
                        let store = match store_memo {
                            Some((type_key, store)) if type_key == data.node_type => store,
                            _ => {
                                let store = self.graph.graph.column_store(data.node_type);
                                store_memo = Some((data.node_type, store));
                                store
                            }
                        };
                        let resolved = data
                            .properties
                            .columnar_row_id()
                            .and_then(|row_id| store.map(|store| (&**store, row_id)));
                        NodeView::new(data, resolved)
                    });
                    key_scratch.extend(direct_group_properties.iter().map(
                        |(property, key, pre_resolved)| match node.as_ref() {
                            Some(node) if *pre_resolved => {
                                resolve_node_property_keyed(node, property, *key, self.graph)
                            }
                            Some(node) => resolve_node_property(node, property, self.graph),
                            None => Value::Null,
                        },
                    ));
                } else {
                    *eval_row
                        .node_bindings
                        .get_mut(group_var)
                        .expect("group binding inserted before property aggregation") = node_idx;
                    for &idx in &group_key_indices {
                        key_scratch.push(self.evaluate_expression(
                            &return_clause.items[idx].expression,
                            &eval_row,
                        )?);
                    }
                }
                merge_property_group(&mut group_index, &mut groups, &key_scratch, node_idx, match_count)?;
            }

            if let Some(&(_, descending, limit)) = top_k.as_ref() {
                if descending {
                    groups.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
                } else {
                    groups.sort_unstable_by(|a, b| a.2.cmp(&b.2).then_with(|| a.1.cmp(&b.1)));
                }
                groups.truncate(limit);
            } else if let Some(&(_, descending, limit)) = candidate_emit.as_ref() {
                let mut counts: Vec<i64> = groups.iter().map(|group| group.2).collect();
                if descending {
                    counts.sort_unstable_by(|a, b| b.cmp(a));
                } else {
                    counts.sort_unstable();
                }
                if let Some(&threshold) = counts.get(limit.saturating_sub(1)) {
                    groups.retain(|group| {
                        if descending {
                            group.2 >= threshold
                        } else {
                            group.2 <= threshold
                        }
                    });
                }
            }

            let mut rows = Vec::with_capacity(groups.len());
            for (values, representative, count) in groups {
                let mut projected = Bindings::with_capacity(return_clause.items.len());
                for (&idx, value) in group_key_indices.iter().zip(values) {
                    projected.insert(
                        return_item_column_name(&return_clause.items[idx]),
                        value,
                    );
                }
                for &idx in &count_indices {
                    projected.insert(
                        return_item_column_name(&return_clause.items[idx]),
                        Value::Int64(count),
                    );
                }
                let mut row = ResultRow::from_projected(projected);
                row.node_bindings
                    .insert(group_var.to_string(), representative);
                rows.push(row);
            }
            rows
        } else if let Some(&(_, descending, limit)) = top_k.as_ref() {
            use std::cmp::Reverse;
            use std::collections::BinaryHeap;

            // Edge-centric aggregation: for 3-element patterns with a typed connection,
            // scan ALL edges of that type once and accumulate counts by peer. O(E_type)
            // sequential I/O instead of O(all_nodes × per_node_lookup).
            // This is critical for untyped group nodes (e.g., RETURN b.title, count(a))
            // where the node-centric path would iterate 124M nodes.
            //
            // Skipped when `distinct_count` is set: this path counts edges,
            // not distinct peers, and would overcount for any pattern with
            // multi-edges between the same pair.
            let edge_conn_type = match &pattern.elements[1] {
                PatternElement::Edge(ep) => ep.connection_type.as_ref(),
                _ => None,
            };
            let edge_direction = match &pattern.elements[1] {
                PatternElement::Edge(ep) => Some(ep.direction),
                _ => None,
            };
            let group_node_props = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(np) => &np.properties,
                _ => &None,
            };
            let group_node_type = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(np) => np.node_type.as_deref(),
                _ => None,
            };
            let other_elem_idx = if group_elem_idx == 0 {
                last_elem_idx
            } else {
                0
            };
            let other_node_unconstrained = matches!(
                &pattern.elements[other_elem_idx],
                PatternElement::Node(np)
                    if np.node_type.is_none()
                        && !np.multi_label_constrained()
                        && np.properties.as_ref().is_none_or(|props| props.is_empty())
            );
            let edge_histogram_safe = self.edge_histogram_safe(&pattern.elements[1]);
            if let (false, 3, Some(ct_str), None, true, true) = (
                distinct_count,
                pattern.elements.len(),
                edge_conn_type,
                group_node_props.as_ref(),
                other_node_unconstrained,
                edge_histogram_safe,
            ) {
                let conn_key = InternedKey::from_str(ct_str);
                // Determine whether `group` is the SEMANTIC TARGET of the edge.
                // The persistent peer-count histogram is keyed by edge target,
                // so the fast path applies whenever group=target — regardless
                // of whether the planner reversed the pattern.
                //
                //   user wrote                  →  after `optimize_pattern_start_node`
                //   (a)-[:E]->(b:T)             →  (b:T)<-[:E]-(a)
                //   group_elem_idx = 2          →  group_elem_idx = 0
                //   edge.direction = Outgoing   →  edge.direction = Incoming
                //
                // In both shapes `b` is the semantic target. lookup_peer_counts
                // serves both. group=source (e.g. RETURN a, count(b)) needs a
                // different histogram; that case still falls back to slow path.
                let group_is_target = matches!(
                    (group_elem_idx, edge_direction),
                    (2, Some(EdgeDirection::Outgoing)) | (0, Some(EdgeDirection::Incoming))
                );

                if group_is_target {
                    self.check_deadline()?;
                    // Fast path: persistent per-(conn_type, peer) histogram
                    // answers in O(distinct-peers). Falls back to edge_endpoints
                    // scan for in-memory graphs and older disk graphs that
                    // lack the histogram.
                    let counts = if let Some(cached) = self.graph.graph.lookup_peer_counts(conn_key)
                    {
                        cached
                    } else {
                        self.graph.graph.count_edges_grouped_by_peer(
                            conn_key,
                            Direction::Outgoing,
                            self.deadline,
                        )?
                    };
                    // Optional per-peer type filter. When the group node carries
                    // a `:Type` label, restrict peers to that type via O(log n)
                    // binary search on `type_indices[T]` (sorted by construction
                    // — see `TypeNodesRef::binary_search_idx`). Pure CPU work;
                    // avoids the random mmap reads of `node_type_of` on disk-
                    // backed graphs that dominated the pre-fix wall time.
                    let type_index_view =
                        group_node_type.and_then(|nt| self.graph.type_indices.get(nt));
                    let peer_passes_type = |peer: u32| -> bool {
                        match &type_index_view {
                            None => true,
                            Some(view) => view
                                .binary_search_idx(petgraph::graph::NodeIndex::new(peer as usize)),
                        }
                    };
                    let heap: BinaryHeap<Reverse<(i64, u32)>> = if descending {
                        let mut h = BinaryHeap::with_capacity(limit + 1);
                        for (&peer, &count) in &counts {
                            if !peer_passes_type(peer) {
                                continue;
                            }
                            h.push(Reverse((count, peer)));
                            if h.len() > limit {
                                h.pop();
                            }
                        }
                        h
                    } else {
                        // For ASC we need a max-heap — use negative trick
                        let mut h = BinaryHeap::with_capacity(limit + 1);
                        for (&peer, &count) in &counts {
                            if !peer_passes_type(peer) {
                                continue;
                            }
                            h.push(Reverse((-count, peer)));
                            if h.len() > limit {
                                h.pop();
                            }
                        }
                        h
                    };

                    let top: Vec<_> = heap.into_sorted_vec();
                    let mut rows = Vec::with_capacity(top.len());
                    for Reverse((score, peer)) in &top {
                        let count = if descending { *score } else { -*score };
                        let node_idx = petgraph::graph::NodeIndex::new(*peer as usize);
                        rows.push(build_row(node_idx, count)?);
                    }
                    return Ok(ResultSet {
                        rows,
                        columns: return_clause
                            .items
                            .iter()
                            .map(return_item_column_name)
                            .collect(),
                        lazy_return_items: None,
                    });
                }

                // Group at SOURCE — semantic dual of the target case. The
                // persistent histogram is keyed by edge target, so there is
                // nothing to look up; the source-keyed counts are built on
                // the fly below. The prior node-centric path hit the 30 s
                // timeout on `MATCH (h:human)-[:P166]->(award) ...`.
                let group_is_source = matches!(
                    (group_elem_idx, edge_direction),
                    (0, Some(EdgeDirection::Outgoing)) | (2, Some(EdgeDirection::Incoming))
                );
                if group_is_source {
                    self.check_deadline()?;
                    // No persistent source-keyed histogram exists, so we
                    // accept a sequential scan of edge_endpoints to build
                    // the equivalent on the fly. `count_edges_grouped_by_peer`
                    // with Direction::Incoming is the source-keyed dual of
                    // the target-keyed call, and it's already MADV_SEQUENTIAL
                    // tuned (~14s for Wikidata's 13.8 GB edge_endpoints,
                    // bounded by the deadline).
                    //
                    // The earlier-considered `for_each_edge_of_conn_type` path
                    // (using `conn_type_index_sources` + per-source CSR walks)
                    // is asymptotically O(distinct sources × log fan-out)
                    // but its random reads on cold mmap pages thrash the page
                    // cache — measured at >100s on the same query that the
                    // sequential variant runs in 14s. Sequential I/O wins
                    // even when total bytes are higher.
                    let counts = self.graph.graph.count_edges_grouped_by_peer(
                        conn_key,
                        Direction::Incoming,
                        self.deadline,
                    )?;
                    // Same per-source type filter as the target branch — sorted
                    // `type_indices[T]` + binary search.
                    let type_index_view =
                        group_node_type.and_then(|nt| self.graph.type_indices.get(nt));
                    let source_passes_type = |src: u32| -> bool {
                        match &type_index_view {
                            None => true,
                            Some(view) => view
                                .binary_search_idx(petgraph::graph::NodeIndex::new(src as usize)),
                        }
                    };
                    let heap: BinaryHeap<Reverse<(i64, u32)>> = if descending {
                        let mut h = BinaryHeap::with_capacity(limit + 1);
                        for (&src, &count) in &counts {
                            if !source_passes_type(src) {
                                continue;
                            }
                            h.push(Reverse((count, src)));
                            if h.len() > limit {
                                h.pop();
                            }
                        }
                        h
                    } else {
                        let mut h = BinaryHeap::with_capacity(limit + 1);
                        for (&src, &count) in &counts {
                            if !source_passes_type(src) {
                                continue;
                            }
                            h.push(Reverse((-count, src)));
                            if h.len() > limit {
                                h.pop();
                            }
                        }
                        h
                    };
                    let top: Vec<_> = heap.into_sorted_vec();
                    let mut rows = Vec::with_capacity(top.len());
                    for Reverse((score, src)) in &top {
                        let count = if descending { *score } else { -*score };
                        let node_idx = petgraph::graph::NodeIndex::new(*src as usize);
                        rows.push(build_row(node_idx, count)?);
                    }
                    return Ok(ResultSet {
                        rows,
                        columns: return_clause
                            .items
                            .iter()
                            .map(return_item_column_name)
                            .collect(),
                        lazy_return_items: None,
                    });
                }
            }

            // Node-centric top-K path: reached when the edge-centric
            // preconditions above fail — DISTINCT counts, 5-element patterns,
            // an untyped/filtered/alternating edge, a constrained group or
            // opposite endpoint, or an undirected (`-[]-`) edge, which is
            // neither group_is_target nor group_is_source.
            let group_node_type = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(np) => np.node_type.as_deref(),
                _ => None,
            };
            let group_node_props = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(np) => &np.properties,
                _ => &None,
            };
            let group_indices: Vec<petgraph::graph::NodeIndex> = if let Some(nt) = group_node_type {
                self.graph
                    .type_indices
                    .get(nt)
                    .map(|v| self.filtered_nodes(v.iter()))
                    .unwrap_or_default()
            } else {
                self.filtered_nodes(self.graph.graph.node_indices())
            };

            let prop_executor = group_node_props.as_ref().map(|_| {
                self.pattern_executor(None, None)
            });

            if descending {
                let mut heap: BinaryHeap<Reverse<(i64, petgraph::graph::NodeIndex)>> =
                    BinaryHeap::with_capacity(limit + 1);
                for (scan_count, &node_idx) in group_indices.iter().enumerate() {
                    if scan_count.is_multiple_of(10000) {
                        self.check_deadline()?;
                    }
                    if let Some(ref props) = group_node_props {
                        if !prop_executor
                            .as_ref()
                            .expect(
                                "invariant: prop_executor is Some when group_node_props is Some",
                            )
                            .node_matches_properties_pub(node_idx, props)
                        {
                            continue;
                        }
                    }
                    let count = count_for_node(node_idx)?;
                    if count == 0 {
                        continue;
                    }
                    heap.push(Reverse((count, node_idx)));
                    if heap.len() > limit {
                        heap.pop();
                    }
                }
                let top: Vec<_> = heap
                    .into_sorted_vec()
                    .into_iter()
                    .map(|Reverse(x)| x)
                    .collect();
                let mut rows = Vec::with_capacity(top.len());
                for (count, node_idx) in top {
                    rows.push(build_row(node_idx, count)?);
                }
                rows
            } else {
                let mut heap: BinaryHeap<(i64, petgraph::graph::NodeIndex)> =
                    BinaryHeap::with_capacity(limit + 1);
                for (scan_count, &node_idx) in group_indices.iter().enumerate() {
                    if scan_count.is_multiple_of(10000) {
                        self.check_deadline()?;
                    }
                    if let Some(ref props) = group_node_props {
                        if !prop_executor
                            .as_ref()
                            .expect(
                                "invariant: prop_executor is Some when group_node_props is Some",
                            )
                            .node_matches_properties_pub(node_idx, props)
                        {
                            continue;
                        }
                    }
                    let count = count_for_node(node_idx)?;
                    if count == 0 {
                        continue;
                    }
                    heap.push((count, node_idx));
                    if heap.len() > limit {
                        heap.pop();
                    }
                }
                let top: Vec<_> = heap.into_sorted_vec();
                let mut rows = Vec::with_capacity(top.len());
                for (count, node_idx) in top {
                    rows.push(build_row(node_idx, count)?);
                }
                rows
            }
        } else {
            // Non-top-k twin of the edge-centric aggregation above: one
            // O(|edges-of-type|) sequential pass instead of the
            // O(|target-nodes| × avg-degree) per-node scan — essential when
            // the group variable is untyped (124 M candidates on Wikidata).
            let edge_conn_type = match &pattern.elements[1] {
                PatternElement::Edge(ep) => ep.connection_type.as_ref(),
                _ => None,
            };
            let edge_direction_nontopk = match &pattern.elements[1] {
                PatternElement::Edge(ep) => Some(ep.direction),
                _ => None,
            };
            let group_node_props_nontopk = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(np) => &np.properties,
                _ => &None,
            };
            let group_node_type_nontopk = match &pattern.elements[group_elem_idx] {
                PatternElement::Node(np) => np.node_type.as_deref(),
                _ => None,
            };
            let other_elem_idx_nontopk = if group_elem_idx == 0 {
                last_elem_idx
            } else {
                0
            };
            let other_node_unconstrained_nontopk = matches!(
                &pattern.elements[other_elem_idx_nontopk],
                PatternElement::Node(np)
                    if np.node_type.is_none()
                        && !np.multi_label_constrained()
                        && np.properties.as_ref().is_none_or(|props| props.is_empty())
            );
            let edge_histogram_safe_nontopk = self.edge_histogram_safe(&pattern.elements[1]);
            // Same direction-aware "group is target" predicate as the top-K
            // branch (see comment there for the post-reversal case). Pre-fix
            // this read `, 2` against group_elem_idx, which silently bailed
            // typed-target queries to the slow node-centric scan.
            let group_is_target_nontopk = matches!(
                (group_elem_idx, edge_direction_nontopk),
                (2, Some(EdgeDirection::Outgoing)) | (0, Some(EdgeDirection::Incoming))
            );
            let edge_centric_rows = if let (false, 3, Some(ct_str), None, true, true, true) = (
                distinct_count,
                pattern.elements.len(),
                edge_conn_type,
                group_node_props_nontopk.as_ref(),
                group_is_target_nontopk,
                other_node_unconstrained_nontopk,
                edge_histogram_safe_nontopk,
            ) {
                let conn_key = InternedKey::from_str(ct_str);
                self.check_deadline()?;
                // Fast path: persistent histogram. See matching comment at the
                // top-k branch.
                let counts = if let Some(cached) = self.graph.graph.lookup_peer_counts(conn_key) {
                    cached
                } else {
                    self.graph.graph.count_edges_grouped_by_peer(
                        conn_key,
                        Direction::Outgoing,
                        self.deadline,
                    )?
                };
                // Optional per-peer type filter — same shape as the top-K
                // branch. Drops peers whose type doesn't match the group
                // node's `:Type` label before any row is materialised; for
                // 295k peers + a downstream LIMIT this avoids 13s of
                // build_row work that would be thrown away.
                let type_index_view_nontopk =
                    group_node_type_nontopk.and_then(|nt| self.graph.type_indices.get(nt));
                let peer_passes_type_nontopk = |peer: u32| -> bool {
                    match &type_index_view_nontopk {
                        None => true,
                        Some(view) => {
                            view.binary_search_idx(petgraph::graph::NodeIndex::new(peer as usize))
                        }
                    }
                };

                // Multi-key ORDER BY LIMIT stays in the pipeline (fusion sets
                // `candidate_emit` instead of `top_k`). Trim via a heap on the
                // primary key, grab the threshold, then build rows only for
                // entries whose primary count is ≥ threshold; downstream
                // OrderBy + Limit re-sort with the full multi-key spec and
                // trim to K. For P31-class-counts-shaped data this drops
                // `build_row` calls (each of which resolves `c.title`) from
                // O(distinct peers) to O(~K).
                let emit_rows: Vec<ResultRow> =
                    if let Some(&(_, descending, k)) = candidate_emit.as_ref() {
                        use std::cmp::Reverse;
                        use std::collections::BinaryHeap;
                        let threshold: i64 = if descending {
                            let mut h: BinaryHeap<Reverse<i64>> = BinaryHeap::with_capacity(k + 1);
                            for (&peer, &c) in &counts {
                                if !peer_passes_type_nontopk(peer) {
                                    continue;
                                }
                                h.push(Reverse(c));
                                if h.len() > k {
                                    h.pop();
                                }
                            }
                            h.peek().map(|Reverse(c)| *c).unwrap_or(i64::MIN)
                        } else {
                            let mut h: BinaryHeap<i64> = BinaryHeap::with_capacity(k + 1);
                            for (&peer, &c) in &counts {
                                if !peer_passes_type_nontopk(peer) {
                                    continue;
                                }
                                h.push(c);
                                if h.len() > k {
                                    h.pop();
                                }
                            }
                            h.peek().copied().unwrap_or(i64::MAX)
                        };
                        let mut rows = Vec::new();
                        for (&peer, &count) in &counts {
                            if !peer_passes_type_nontopk(peer) {
                                continue;
                            }
                            let keep = if descending {
                                count >= threshold
                            } else {
                                count <= threshold
                            };
                            if !keep {
                                continue;
                            }
                            self.check_deadline()?;
                            let node_idx = petgraph::graph::NodeIndex::new(peer as usize);
                            rows.push(build_row(node_idx, count)?);
                        }
                        rows
                    } else {
                        let mut rows = Vec::with_capacity(counts.len());
                        for (peer, count) in counts {
                            if !peer_passes_type_nontopk(peer) {
                                continue;
                            }
                            self.check_deadline()?;
                            let node_idx = petgraph::graph::NodeIndex::new(peer as usize);
                            rows.push(build_row(node_idx, count)?);
                        }
                        rows
                    };
                Some(emit_rows)
            } else {
                None
            };

            if let Some(rows) = edge_centric_rows {
                rows
            } else {
                // Node-centric fallback: the only path that actually needs
                // `group_matches`. Computing it earlier turned an untyped
                // group target (e.g. `c` in
                // `MATCH ()-[:P31]->(c) RETURN c.title, count(*) …`) into
                // a full-graph node scan ahead of the histogram fast path
                // — 14.7 M nodes on wiki1000m, ~3.5 s of work the fast
                // path never reads. Build it here, where it's used.
                let group_only_pattern = crate::graph::core::pattern_matching::Pattern {
                    elements: vec![pattern.elements[group_elem_idx].clone()],
                };
                let executor =
                    self.pattern_executor(None, None);
                let group_matches = executor.execute(&group_only_pattern)?;
                let mut rows = Vec::with_capacity(group_matches.len());
                for (scan_count, m) in group_matches.iter().enumerate() {
                    if scan_count.is_multiple_of(2048) {
                        self.check_deadline()?;
                    }
                    let Some(node_idx) = extract_node_idx(m) else {
                        continue;
                    };
                    let match_count = count_for_node(node_idx)?;
                    // MATCH semantics: skip nodes with zero matching edges
                    if match_count == 0 {
                        continue;
                    }
                    rows.push(build_row(node_idx, match_count)?);
                }
                rows
            }
        };

        // Apply HAVING post-aggregation. Cheap: the row set is at most the
        // number of distinct group keys, which is bounded by the type/peer
        // cardinality (thousands to tens of thousands), not the edge count.
        let mut result_rows = result_rows;
        if let Some(ref having) = return_clause.having {
            augment_rows_with_aggregate_keys(&mut result_rows, &return_clause.items);
            self.retain_rows_matching(&mut result_rows, having)?;
        }

        let columns: Vec<String> = return_clause
            .items
            .iter()
            .map(return_item_column_name)
            .collect();

        Ok(ResultSet {
            rows: result_rows,
            columns,
            lazy_return_items: None,
        })
    }

    /// Discover fused-scan candidates through the shared pattern matcher.
    /// This preserves multi-label semantics while reusing id, equality, IN,
    /// range, prefix, global, and backend-specific indexes. The fused operator
    /// still owns expression evaluation and aggregation/top-K maintenance.
    /// Under a valid-time filter every route of the fused MATCH/RETURN
    /// aggregate must test the node and relationship masks. The per-node
    /// counters, the matcher scans and `filtered_nodes` do; the type-wide
    /// peer histograms and the two-hop counters do not, so the planner fuses
    /// only 3-element patterns on a guarded scope and this refuses the rest.
    pub(in crate::graph::languages::cypher::executor) fn reject_unguarded_fused_shape(&self, pattern: &Pattern) -> Result<(), String> {
        if self.graph_filter().is_some() && pattern.elements.len() != 3 {
            return Err("internal: a 5-element fused aggregate has no guarded form, so it \
                        cannot run under FOR VALID_TIME AS OF"
                .into());
        }
        Ok(())
    }

    /// The MATCH/WITH form's backstop: both its patterns are 3-element by
    /// construction, and a guarded scope refuses any other shape.
    fn reject_unguarded_with_shapes(
        &self,
        primary: &MatchClause,
        secondary: Option<&MatchClause>,
    ) -> Result<(), String> {
        for clause in std::iter::once(primary).chain(secondary) {
            self.reject_unguarded_fused_shape(&clause.patterns[0])?;
        }
        Ok(())
    }

    /// `nodes` as a list, only those the statement's valid-time filter admits.
    fn filtered_nodes(&self, nodes: impl Iterator<Item = NodeIndex>) -> Vec<NodeIndex> {
        match self.graph_filter() {
            Some(filter) => nodes.filter(|&idx| filter.admits_node(self.graph, idx)).collect(),
            None => nodes.collect(),
        }
    }

    /// Whether a per-edge-type peer histogram may answer for `edge`: the
    /// histogram counts every edge of the type, masked or not, so a
    /// valid-time filter rules it out.
    fn edge_histogram_safe(&self, edge: &PatternElement) -> bool {
        self.graph_filter().is_none()
            && matches!(
                edge,
                PatternElement::Edge(ep)
                    if ep.connection_types.is_none() && ep.edge_filter.is_none()
            )
    }

    fn fused_scan_candidates(&self, node_pattern: &NodePattern) -> Result<Vec<NodeIndex>, String> {
        self.pattern_executor(None, None)
            .find_matching_nodes_pub(node_pattern)
    }

    /// Fused MATCH (n:Type) [WHERE ...] RETURN group_keys, agg_funcs(...)
    /// Single-pass node scan: iterates nodes directly, evaluates group keys
    /// and aggregates without creating intermediate ResultRows.
    pub(super) fn execute_fused_node_scan_aggregate(
        &self,
        match_clause: &MatchClause,
        where_predicate: Option<&Predicate>,
        return_clause: &ReturnClause,
    ) -> Result<ResultSet, String> {
        use crate::graph::core::pattern_matching::PatternElement;

        let pattern = &match_clause.patterns[0];
        let node_pattern = match &pattern.elements[0] {
            PatternElement::Node(np) => np,
            _ => return Err("FusedNodeScanAggregate: expected node pattern".into()),
        };
        let node_var = node_pattern.variable.as_deref().unwrap_or("_n");

        let node_indices = self.fused_scan_candidates(node_pattern)?;

        let mut group_key_indices = Vec::new();
        let mut agg_indices = Vec::new();
        for (i, item) in return_clause.items.iter().enumerate() {
            if is_aggregate_expression(&item.expression) {
                agg_indices.push(i);
            } else {
                group_key_indices.push(i);
            }
        }

        let folded_group_exprs: Vec<Expression> = group_key_indices
            .iter()
            .map(|&i| self.fold_constants_expr(&return_clause.items[i].expression))
            .collect();

        // Which accumulator fields each aggregate reads (count(DISTINCT …)
        // keeps a value set instead of running values).
        let agg_needs: Vec<AggNeed> = agg_indices
            .iter()
            .map(|&i| AggNeed::of(&return_clause.items[i].expression))
            .collect();

        // Pre-fold WHERE predicate once (converts In → InLiteralSet with HashSet, etc.)
        let folded_where = where_predicate.map(|p| self.fold_constants_pred(p));
        let folded_where_ref = folded_where.as_ref();

        // A probe row carrying exactly the scan's bindings. The real per-row
        // row is built per partition; this one only answers "is this variable
        // bound by the scan?" for the `count(<bound var>)` test below.
        let mut eval_row = ResultRow::new();
        eval_row
            .node_bindings
            .insert(node_var.to_string(), petgraph::graph::NodeIndex::new(0));

        // `None` marks an aggregate whose input is the constant "row present"
        // marker: `count(*)`, and `count(<bound var>)`, which cannot be null and
        // so must not materialise the node value per row. The test reads the
        // scan's bindings, which are fixed for the whole scan.
        let folded_agg_args: Vec<Option<Expression>> = agg_indices
            .iter()
            .map(|&ai| match &return_clause.items[ai].expression {
                Expression::FunctionCall {
                    name,
                    args,
                    distinct,
                } => {
                    let is_row_marker = args.is_empty()
                        || matches!(args[0], Expression::Star)
                        || (!*distinct
                            && name.eq_ignore_ascii_case("count")
                            && matches!(&args[0], Expression::Variable(v)
                                if eval_row.node_bindings.get(v).is_some()
                                    || eval_row.edge_bindings.get(v).is_some()));
                    // Fold the argument, as the materialized aggregation path
                    // does — this operator evaluated it unfolded.
                    (!is_row_marker).then(|| self.fold_constants_expr(&args[0]))
                }
                other => Some(self.fold_constants_expr(other)),
            })
            .collect();

        // Compile the per-row expressions against the scan's single node
        // variable: property routes and borrowed string comparisons resolved
        // once per node type, not once per row. Anything not modelled stays on
        // the interpreter (see `scan_eval`).
        let mut compiler = ScanCompiler::new(self, node_var);
        let compiled_group: Vec<ScanExpr<'_>> = folded_group_exprs
            .iter()
            .map(|expr| compiler.expr(expr))
            .collect();
        let compiled_agg: Vec<Option<ScanExpr<'_>>> = folded_agg_args
            .iter()
            .map(|arg| arg.as_ref().map(|expr| compiler.expr(expr)))
            .collect();
        let compiled_where = folded_where_ref.map(|pred| compiler.pred(pred));
        let mut runtime = compiler.finish();
        let needs_node = !runtime.is_empty();

        // Everything the per-node loop needs that is invariant across
        // partitions. The compiled trees are immutable and shared; only the
        // `ScanRuntime` (route table + store memo) is per-partition mutable
        // state, which is what makes this loop partitionable at all.
        let ctx = ScanPartitionCtx {
            node_var,
            compiled_where: compiled_where.as_ref(),
            compiled_group: &compiled_group,
            compiled_agg: &compiled_agg,
            agg_needs: &agg_needs,
            needs_node,
        };

        let ScanPartial {
            groups,
            accumulators: group_accumulators,
            ..
        } = if self.may_fan_out_scan(node_indices.len(), &ctx) {
            self.scan_partitions_parallel(&node_indices, &ctx, &runtime)?
        } else {
            let interrupt = ParallelInterrupt::new(|| self.check_deadline().err());
            self.scan_partition(&node_indices, &ctx, &mut runtime, &interrupt)?
        };

        let columns: Vec<String> = return_clause
            .items
            .iter()
            .map(return_item_column_name)
            .collect();

        // Handle empty-set aggregation: pure aggregation with no group keys
        // and no matching nodes should return one row with defaults (count=0, sum=0, etc.)
        if groups.is_empty() && group_key_indices.is_empty() {
            let empty_rows: Vec<&ResultRow> = Vec::new();
            let mut projected = Bindings::with_capacity(return_clause.items.len());
            for &item_idx in &agg_indices {
                let item = &return_clause.items[item_idx];
                let key = return_item_column_name(item);
                let val = self.evaluate_aggregate_with_rows(&item.expression, &empty_rows)?;
                projected.insert(key, val);
            }
            return Ok(ResultSet {
                rows: vec![ResultRow::from_projected(projected)],
                columns,
                lazy_return_items: None,
            });
        }

        let mut result_rows = Vec::with_capacity(groups.len());

        for (gi, (group_key_values, first_node_idx)) in groups.iter().enumerate() {
            let mut projected = Bindings::with_capacity(return_clause.items.len());

            for (ki, &item_idx) in group_key_indices.iter().enumerate() {
                let key = return_item_column_name(&return_clause.items[item_idx]);
                projected.insert(key, group_key_values[ki].clone());
            }

            let acc = &group_accumulators[gi];
            for (ai, &item_idx) in agg_indices.iter().enumerate() {
                let item = &return_clause.items[item_idx];
                let key = return_item_column_name(item);
                let val =
                    self.inline_accumulator_value(item, acc, ai, node_var, *first_node_idx)?;
                projected.insert(key, val);
            }

            let mut row = ResultRow::from_projected(projected);
            row.node_bindings
                .insert(node_var.to_string(), *first_node_idx);
            result_rows.push(row);
        }

        if let Some(ref having) = return_clause.having {
            augment_rows_with_aggregate_keys(&mut result_rows, &return_clause.items);
            self.retain_rows_matching(&mut result_rows, having)?;
        }

        if return_clause.distinct {
            let mut seen = HashSet::new();
            result_rows.retain(|row| {
                let key: Vec<Value> = columns
                    .iter()
                    .map(|c| row.projected.get(c).cloned().unwrap_or(Value::Null))
                    .collect();
                seen.insert(key)
            });
        }

        Ok(ResultSet {
            rows: result_rows,
            columns,
            lazy_return_items: None,
        })
    }

    /// Fused MATCH (n:Type) [WHERE] RETURN expressions ORDER BY keys LIMIT k.
    /// Single-pass scan: iterates nodes, evaluates the sort-key tuple per node,
    /// maintains a K-element heap. RETURN expressions are only evaluated for the
    /// K winners. Avoids materializing all rows.
    ///
    /// Ranking is [`super::ordering::compare_sort_keys`] over the whole key tuple —
    /// the same comparison `execute_order_by` uses — so the fused scan and the
    /// unfused `ORDER BY` + `LIMIT` pipeline select and order identical rows,
    /// including ties and NULL keys.
    pub(super) fn execute_fused_node_scan_top_k(
        &self,
        match_clause: &MatchClause,
        where_predicate: Option<&Predicate>,
        return_clause: &ReturnClause,
        sort_keys: &[FusedSortKey],
        limit: usize,
    ) -> Result<ResultSet, String> {
        use crate::graph::core::pattern_matching::PatternElement;

        let pattern = &match_clause.patterns[0];
        let node_pattern = match &pattern.elements[0] {
            PatternElement::Node(np) => np,
            _ => return Err("FusedNodeScanTopK: expected node pattern".into()),
        };
        let node_var = node_pattern.variable.as_deref().unwrap_or("_n");

        let node_indices = self.fused_scan_candidates(node_pattern)?;

        let folded_keys: Vec<Expression> = sort_keys
            .iter()
            .map(|key| self.fold_constants_expr(&key.expression))
            .collect();
        let specs: Vec<SortSpec> = sort_keys
            .iter()
            .map(|key| SortSpec {
                ascending: key.ascending,
                nulls: key.nulls,
            })
            .collect();
        let folded_where = where_predicate.map(|p| self.fold_constants_pred(p));
        let folded_where_ref = folded_where.as_ref();

        let mut eval_row = ResultRow::new();
        eval_row
            .node_bindings
            .insert(node_var.to_string(), petgraph::graph::NodeIndex::new(0));

        let mut collector: TopKCollector<petgraph::graph::NodeIndex> =
            TopKCollector::new(specs, limit);
        let mut key_buf: Vec<Value> = Vec::with_capacity(folded_keys.len());
        let mut cutoff: Option<i64> = None;

        // Both the sort keys and the filter run on every candidate, so both are
        // compiled against the scan's node variable (see `scan_eval`); the
        // RETURN expressions run only for the K winners and stay interpreted.
        let mut compiler = ScanCompiler::new(self, node_var);
        let compiled_keys: Vec<ScanExpr<'_>> =
            folded_keys.iter().map(|expr| compiler.expr(expr)).collect();
        let compiled_where = folded_where_ref.map(|pred| compiler.pred(pred));
        let mut runtime = compiler.finish();
        let needs_node = !runtime.is_empty();

        for (scan_count, &node_idx) in node_indices.iter().enumerate() {
            if scan_count.is_multiple_of(10000) {
                self.check_deadline()?;
            }

            *eval_row
                .node_bindings
                .get_mut(node_var)
                .expect("invariant: node_var binding inserted upstream by pattern match") =
                node_idx;

            // One view per node — the store handle and the property routes are
            // memoised by node type.
            let node = if needs_node {
                runtime.bind(self.graph, node_idx)
            } else {
                None
            };

            // WHERE filter; an evaluation error fails the query.
            if let Some(pred) = &compiled_where {
                if !pred.keeps_row(self, &runtime, node.as_ref(), &eval_row)? {
                    continue;
                }
            }

            // A first key held in a typed timestamp column is compared as the
            // stored integer: a row strictly worse than the worst retained one
            // cannot enter the top-K, so it is skipped without being decoded.
            if let (Some(ScanExpr::Prop(slot)), Some(cutoff)) = (compiled_keys.first(), cutoff) {
                if let Some(micros) = runtime.timestamp_micros(node.as_ref(), *slot) {
                    if !collector.beats_first_micros(micros, cutoff) {
                        continue;
                    }
                }
            }

            // Evaluate the sort-key tuple; only a candidate that would enter
            // the top-K pays for an owned key tuple.
            key_buf.clear();
            for expr in &compiled_keys {
                key_buf.push(expr.eval(self, &runtime, node.as_ref(), &eval_row)?);
            }
            if collector.accepts(&key_buf, scan_count) {
                collector.push(&key_buf, scan_count, node_idx);
                cutoff = collector.first_key_micros();
            }
        }
        let winners = collector.into_sorted();

        // Build RETURN expressions only for the K winners. A column that *is* a
        // sort key reuses the computed key instead of a second evaluation.
        let folded_return_exprs: Vec<Expression> = return_clause
            .items
            .iter()
            .map(|item| self.fold_constants_expr(&item.expression))
            .collect();
        let columns: Vec<String> = return_clause
            .items
            .iter()
            .map(return_item_column_name)
            .collect();
        let mut key_of_item: Vec<Option<usize>> = vec![None; return_clause.items.len()];
        for (key_idx, key) in sort_keys.iter().enumerate() {
            if let Some(item_idx) = key.return_item {
                if key_of_item[item_idx].is_none() {
                    key_of_item[item_idx] = Some(key_idx);
                }
            }
        }

        let mut result_rows = Vec::with_capacity(winners.len());
        for (keys, winner_idx) in &winners {
            *eval_row
                .node_bindings
                .get_mut(node_var)
                .expect("invariant: node_var binding inserted upstream") = *winner_idx;
            let mut projected = Bindings::with_capacity(columns.len());
            for (j, column) in columns.iter().enumerate() {
                let val = match key_of_item[j] {
                    Some(key_idx) => keys[key_idx].clone(),
                    None => self.evaluate_expression(&folded_return_exprs[j], &eval_row)?,
                };
                projected.insert(column.clone(), val);
            }
            result_rows.push(ResultRow::from_projected(projected));
        }

        Ok(ResultSet {
            rows: result_rows,
            columns,
            lazy_return_items: None,
        })
    }

    /// Fused MATCH + WITH count() — same as `execute_fused_match_return_aggregate`
    /// but produces ResultSet for pipeline continuation (WITH semantics).
    ///
    /// When `secondary_match` is `Some`, the planner has folded a second
    /// adjacent MATCH whose edge variable is consumed only by the WITH's
    /// count(). The primary `match_clause` enumerates group keys (via the
    /// fully-executed pattern, so its filters apply); the secondary clause's
    /// pattern provides the count shape (edge type/direction/target filter).
    /// Per group key the executor counts the secondary pattern through a
    /// `GroupCounter`: `try_count_simple_pattern`'s degree fast path
    /// (count_edges_filtered) without materializing edge rows, or a cached
    /// per-node histogram once repeated walks have paid for building one.
    pub(super) fn execute_fused_match_with_aggregate(
        &self,
        match_clause: &MatchClause,
        with_clause: &WithClause,
        secondary_match: Option<&MatchClause>,
        top_k: Option<&AggregateTopK>,
        distinct_count: bool,
        _existing: ResultSet,
    ) -> Result<ResultSet, String> {
        self.reject_unguarded_with_shapes(match_clause, secondary_match)?;
        let pattern = &match_clause.patterns[0];

        let first_var = match &pattern.elements[0] {
            PatternElement::Node(np) => np.variable.as_ref(),
            _ => return Err("FusedMatchWithAggregate: expected node pattern".into()),
        };
        let second_var = match &pattern.elements[2] {
            PatternElement::Node(np) => np.variable.as_ref(),
            _ => return Err("FusedMatchWithAggregate: expected node pattern".into()),
        };

        let group_var = fused_with_group_var(with_clause)?;

        let group_elem_idx = if first_var.is_some_and(|v| v == group_var) {
            0
        } else if second_var.is_some_and(|v| v == group_var) {
            2
        } else {
            return Err("FusedMatchWithAggregate: group variable not in pattern".into());
        };

        let mut group_key_indices = Vec::new();
        let mut count_indices = Vec::new();
        for (i, item) in with_clause.items.iter().enumerate() {
            if is_aggregate_expression(&item.expression) {
                count_indices.push(i);
            } else {
                group_key_indices.push(i);
            }
        }

        let columns: Vec<String> = with_clause
            .items
            .iter()
            .map(|item| {
                item.alias
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", item.expression))
            })
            .collect();

        // Edge-centric aggregation via peer_count_histogram (shape
        // preconditions on `try_fast_with_aggregate_via_histogram`).
        //
        // Tried BEFORE computing `group_matches`, because
        // `group_matches = executor.execute(&MATCH (c))` for an untyped group
        // target scans every node in the graph — on wiki1000m that's a
        // 14.7 M-node full scan (~3 s) the histogram path never looks at.
        // Running it only when the slow path actually fires cuts
        // `WITH P27 count` from 5.4 s to under 500 ms at 1 B triples.
        //
        // Skipped for the two-MATCH shape (a separate pattern drives the
        // count, so a histogram keyed on M1's edge type answers the wrong
        // question) and for distinct counts (it counts edges, not peers).
        if secondary_match.is_none() && !distinct_count {
            if let Some(rows) = self.try_fast_with_aggregate_via_histogram(
                pattern,
                with_clause,
                &columns,
                group_var,
                group_elem_idx,
                &group_key_indices,
                &count_indices,
            )? {
                return Ok(ResultSet {
                    rows,
                    columns,
                    lazy_return_items: None,
                });
            }
        }

        // Fast path didn't apply (non-disk backend, unsupported pattern
        // shape, two-MATCH fusion, etc.). Now enumerate group keys for the
        // fall-back aggregation.
        //
        // Single-MATCH case: the group node is one end of M1's edge —
        // execute just that node pattern. Counts via M1's full pattern
        // filter out non-edge-target nodes downstream (count == 0 → skip).
        //
        // Two-MATCH case: M1 carries the constraint that defines the group
        // key set (e.g. `(w)-[:P106]->({nid:'Q36180'})` only matches w's
        // that are writers). Execute M1 fully so its filters apply. The
        // count then runs against M2's pattern, which is anchored on the
        // shared variable per group key.
        let executor = self.pattern_executor(None, None);
        let count_pattern: &crate::graph::core::pattern_matching::Pattern =
            if let Some(m2) = secondary_match {
                &m2.patterns[0]
            } else {
                pattern
            };
        let group_matches = if secondary_match.is_some() {
            executor.execute(pattern)?
        } else {
            let group_only_pattern = crate::graph::core::pattern_matching::Pattern {
                elements: vec![pattern.elements[group_elem_idx].clone()],
            };
            executor.execute(&group_only_pattern)?
        };

        // Phase 1 — sequential: distinct group-key NodeIndices plus, for the
        // two-MATCH shape, how many times M1 bound each of them.
        let (group_keys, m1_multiplicity) =
            collect_fused_group_keys(&group_matches, group_var, secondary_match.is_some());

        // Phase 2 — parallel: degree count per group key. Each
        // try_count_simple_pattern call is read-only against the graph and
        // independent of every other call, so rayon over many keys
        // overlaps the per-call mmap reads instead of serialising them.
        // Sequential fallback for small group sets so rayon overhead doesn't
        // dominate.
        const PARALLEL_COUNT_THRESHOLD: usize = 4_096;
        let group_var_owned = group_var.to_string();
        let group_counter = GroupCounter::default();
        let count_one = |idx: NodeIndex| -> Result<(NodeIndex, i64), String> {
            let mut bindings = Bindings::with_capacity(1);
            bindings.insert(group_var_owned.clone(), idx);
            let c = if distinct_count {
                self.try_count_distinct_peers(count_pattern, &bindings)?
                    .unwrap_or(0)
            } else {
                group_counter
                    .count(self, count_pattern, &bindings)?
                    .unwrap_or(0)
            };
            let c = c * m1_multiplicity.get(&idx).copied().unwrap_or(1);
            Ok((idx, c))
        };
        let counts: Vec<(NodeIndex, i64)> = if group_keys.len() >= PARALLEL_COUNT_THRESHOLD {
            // Dedicated pool + interrupt poll. Per-key work here is a whole
            // pattern count, so poll on every key rather than per chunk.
            let interrupt =
                crate::graph::parallel::ParallelInterrupt::new(|| self.check_deadline().err());
            let keys = &group_keys;
            crate::graph::parallel::install(|| {
                keys.par_iter()
                    .map(|&idx| {
                        interrupt.check_each()?;
                        count_one(idx)
                    })
                    .collect::<Result<_, _>>()
            })?
        } else {
            let mut sequential = Vec::with_capacity(group_keys.len());
            for &idx in &group_keys {
                sequential.push(count_one(idx)?);
            }
            sequential
        };

        // Phase 2.5 — trim to the planner's absorbed top-K, if any.
        let counts = trim_counts_to_top_k(counts, top_k);

        // Phase 3 — sequential: project group keys + counts into result rows.
        let mut result_rows = self.project_with_aggregate_rows(
            counts,
            with_clause,
            group_var,
            &group_key_indices,
            &count_indices,
        )?;

        if let Some(ref where_clause) = with_clause.where_clause {
            let folded = self.fold_constants_pred(&where_clause.predicate);
            self.retain_rows_matching(&mut result_rows, &folded)?;
        }

        Ok(ResultSet {
            rows: result_rows,
            columns,
            lazy_return_items: None,
        })
    }

    /// Drop every peer whose label is outside `labels` (empty = no
    /// constraint, everything kept). Without this the caller's histogram —
    /// which counts every peer of a connection type — reported a row for
    /// parents of any label, so `MATCH (c)-[:T]->(p:Software) WITH p,
    /// count(c)` answered for `:Api` parents too (silent wrong answer, fixed
    /// 0.17.8). Uses the same `type_indices` binary search as the RETURN-side
    /// fast paths: pure CPU, none of the random `node_type_of` mmap reads
    /// that dominate on disk-backed graphs.
    ///
    /// Sound on the PRIMARY label alone because the planner's
    /// `multi_label_fuse_unsafe` refuses the pattern on any graph where a
    /// constrained label can also be a secondary one, and the caller bails on
    /// `:A:B` AND-chains.
    fn retain_peers_with_labels(
        &self,
        counts: std::collections::HashMap<u32, i64>,
        labels: &[String],
    ) -> std::collections::HashMap<u32, i64> {
        if labels.is_empty() {
            return counts;
        }
        let views: Vec<_> = labels
            .iter()
            .filter_map(|l| self.graph.type_indices.get(l))
            .collect();
        counts
            .into_iter()
            .filter(|(peer, _)| {
                let idx = petgraph::graph::NodeIndex::new(*peer as usize);
                views.iter().any(|v| v.binary_search_idx(idx))
            })
            .collect()
    }

    /// Path (B) of [`Self::try_fast_with_aggregate_via_histogram`]: the source
    /// node is label-constrained, so the precomputed per-peer histogram (which
    /// counts every source) cannot answer. Sweep the connection type's edges
    /// once, keep the edges whose source carries one of `want_keys`, and
    /// accumulate per-peer counts.
    ///
    /// `Ok(None)` means "no disk graph here" — the caller falls back to the
    /// generic per-source counter. An unknown connection type yields an empty
    /// map, which projects to zero rows.
    ///
    /// This previously iterated per source and called `edges_directed_filtered`
    /// for each; every matching edge went through `DiskEdges::next →
    /// make_edge_ref → materialize_edge`, which heap-allocated an `EdgeData`
    /// per edge. On wiki1000m (~11 M P27 edges) that allocation growth hit an
    /// allocator cliff (426 ms at 500 M → 5387 ms at 1 B). The callback form
    /// reads only the (src, tgt) pair we need — no allocation — and restores
    /// the expected ~2× scaling.
    fn sweep_peer_counts_by_typed_source(
        &self,
        ct_str: &str,
        conn_key: InternedKey,
        want_keys: &[InternedKey],
    ) -> Result<Option<std::collections::HashMap<u32, i64>>, String> {
        let mut counts: std::collections::HashMap<u32, i64> = std::collections::HashMap::new();
        if !self.graph.has_connection_type(ct_str) {
            return Ok(Some(counts));
        }
        // `as_disk` looks *through* the write-capture wrapper that
        // `durable=True` / `cdc::enable` install; a bare `Disk` match bailed
        // this whole fast path on every such disk graph.
        let Some(disk) = self.graph.graph.as_disk() else {
            return Ok(None);
        };
        let src_passes = |t: Option<InternedKey>| -> bool { t.is_some_and(|t| want_keys.contains(&t)) };
        let mut deadline_iter: usize = 0;
        let mut deadline_err: Option<String> = None;
        // At small scale the source-centric `for_each_edge_of_conn_type` is
        // cheaper (matching sources are a small fraction of the graph and
        // `edge_endpoints` fits in L3). Past the threshold, its per-source
        // binary search reads `edge_endpoints[edge_idx]` randomly; on
        // wiki1000m (247 MB endpoints, far above the ~32 MB SLC) those miss
        // cache on every comparison and blow aggregation out to ~4.5 s, while
        // the linear sweep is bound by memory bandwidth (~5 ms for 250 MB).
        // The threshold puts `edge_endpoints` (~16 B/edge) comfortably above
        // L3/SLC; below it both paths are sub-200 ms on Wikidata-style data.
        const LINEAR_SCAN_EDGE_COUNT_THRESHOLD: usize = 4_000_000;
        if disk.edge_count() >= LINEAR_SCAN_EDGE_COUNT_THRESHOLD {
            disk.scan_edges_of_conn_type_linear(conn_key.as_u64(), |src, tgt, _edge_idx| {
                deadline_iter = deadline_iter.wrapping_add(1);
                if deadline_iter & ((1 << 17) - 1) == 0 {
                    if let Err(e) = self.check_deadline() {
                        deadline_err = Some(e);
                        return false;
                    }
                }
                if !src_passes(disk.node_type_of(src)) {
                    return true;
                }
                *counts.entry(tgt.index() as u32).or_insert(0) += 1;
                true
            });
        } else {
            self.graph
                .graph
                .for_each_edge_of_conn_type(conn_key, |src, tgt, _edge_idx, _props| {
                    deadline_iter = deadline_iter.wrapping_add(1);
                    if deadline_iter & ((1 << 14) - 1) == 0 {
                        if let Err(e) = self.check_deadline() {
                            deadline_err = Some(e);
                            return false;
                        }
                    }
                    if !src_passes(self.graph.graph.node_type_of(src)) {
                        return true;
                    }
                    *counts.entry(tgt.index() as u32).or_insert(0) += 1;
                    true
                });
        }
        if let Some(e) = deadline_err {
            return Err(e);
        }
        Ok(Some(counts))
    }

    /// Fast path for
    ///   `MATCH (src [:Type])-[:T]->(tgt) WITH tgt, count(src) [AS k] ...`
    /// — answers in O(|distinct peers|) via the `peer_count_histogram`
    /// instead of the per-source iteration that the generic path takes.
    /// Returns `Ok(None)` when the pattern shape, the target
    /// constraints, or the histogram availability make this path unsafe
    /// — caller then uses the per-source iteration.
    ///
    /// Preconditions for the fast path:
    ///   1. Pattern is exactly 3 elements: node, edge, node.
    ///   2. Group variable is the edge's *target* — either spelling, see
    ///      the direction-aware check in the body.
    ///   3. Edge has a connection type (`[:T]`) — required to look up
    ///      the histogram at all.
    ///   4. Neither endpoint has property constraints (`{…}`) — the
    ///      histogram counts every peer, so an added property filter
    ///      would require post-filter which defeats the point.
    ///   5. Neither endpoint carries an `:A:B` AND-chain — both label
    ///      filters below compare a node's PRIMARY label only.
    ///
    /// Label constraints ARE honoured: a typed/alternated source narrows
    /// the sweep (path B), and a typed/alternated group node post-filters
    /// the peer counts. Dropping the latter returned one row per peer of
    /// ANY label — the wrong-answer class `label_constrained_histogram_*`
    /// pins.
    ///
    /// When `lookup_peer_counts` returns `None` (older disk graphs) we
    /// return `Ok(None)` so the caller takes the per-source path.
    #[allow(clippy::too_many_arguments)]
    fn try_fast_with_aggregate_via_histogram(
        &self,
        pattern: &Pattern,
        with_clause: &WithClause,
        columns: &[String],
        group_var: &str,
        group_elem_idx: usize,
        group_key_indices: &[usize],
        count_indices: &[usize],
    ) -> Result<Option<Vec<ResultRow>>, String> {
        if self.graph_filter().is_some() || pattern.elements.len() != 3 {
            return Ok(None);
        }
        // Histogram fast path counts every edge of the given type — it
        // can't apply an arbitrary `edge_filter` pushed from a WHERE
        // clause. Bail when one is present so the caller falls back to
        // per-source iteration via `try_count_simple_pattern`, which
        // does honor the filter inline.
        let edge_pat = match &pattern.elements[1] {
            PatternElement::Edge(ep) => ep,
            _ => return Ok(None),
        };
        if edge_pat.edge_filter.is_some() {
            return Ok(None);
        }
        // The histogram is keyed by a single connection type, so an
        // alternation would need its per-type histograms merged. Reading the
        // singular `connection_type` instead counted only the first branch —
        // a wrong answer. Bail to the caller's per-source counter, which
        // honours every branch at the cost of the O(distinct-peers) shortcut
        // for alternations only.
        if edge_pat.connection_types.is_some() {
            return Ok(None);
        }
        // Same direction-aware "group is target" predicate as the RETURN-
        // aggregate fast paths above. Pre-fix this only matched the user-
        // written shape (index 2 with Outgoing), so the
        // post-`optimize_pattern_start_node` form (index 0 with Incoming)
        // silently bailed.
        let group_is_target = matches!(
            (group_elem_idx, edge_pat.direction),
            (2, EdgeDirection::Outgoing) | (0, EdgeDirection::Incoming)
        );
        if !group_is_target {
            return Ok(None);
        }
        let edge_conn_type = edge_pat.connection_type.as_deref();
        let Some(ct_str) = edge_conn_type else {
            return Ok(None);
        };
        // The element index of the SOURCE side (non-group) of the pattern,
        // which is also the side whose props/type the type-anchor logic
        // below cares about. Mirrors the planner-reversal duality.
        let source_elem_idx = if group_elem_idx == 2 { 0 } else { 2 };
        // Neither endpoint may carry a property constraint (precondition 4).
        let (src_np, tgt_np) = match (
            &pattern.elements[source_elem_idx],
            &pattern.elements[group_elem_idx],
        ) {
            (PatternElement::Node(src), PatternElement::Node(tgt)) => (src, tgt),
            _ => return Ok(None),
        };
        if tgt_np.properties.is_some() || src_np.properties.is_some() {
            return Ok(None);
        }
        // An AND-chain (`:A:B`) asks for secondary-label membership, which
        // neither the peer filter below nor the source sweep can express —
        // both compare a node's PRIMARY label only. Alternation is fine:
        // `label_alternatives` yields every branch and the planner's
        // `multi_label_fuse_unsafe` has already refused the pattern on any
        // graph where a constrained label can also be a secondary one, so a
        // primary-label comparison is exact here.
        if !src_np.extra_labels.is_empty() || !tgt_np.extra_labels.is_empty() {
            return Ok(None);
        }

        let conn_key = InternedKey::from_str(ct_str);
        // Read the SOURCE constraint through `label_alternatives`, not
        // `node_type`: under `:A|B` the latter is branch A alone, so the
        // sweep below would have counted only A-typed sources.
        let src_labels = src_np.label_alternatives();
        let want_type_keys: Option<Vec<InternedKey>> = if src_labels.is_empty() {
            None
        } else {
            Some(src_labels.iter().map(|l| InternedKey::from_str(l)).collect())
        };

        // Two fast paths. (A) no source constraint → precomputed
        // `peer_count_histogram`, O(distinct peers). (B) source is label-
        // constrained → one sweep of the edge type's edges, keeping the ones
        // whose source matches (see `sweep_peer_counts_by_typed_source`).
        let counts: std::collections::HashMap<u32, i64> = match want_type_keys {
            Some(want_keys) => match self.sweep_peer_counts_by_typed_source(
                ct_str, conn_key, &want_keys,
            )? {
                Some(counts) => counts,
                None => return Ok(None),
            },
            None => {
                let Some(h) = self.graph.graph.lookup_peer_counts(conn_key) else {
                    return Ok(None);
                };
                h
            }
        };

        // The histogram counts EVERY peer of the connection type, so the
        // group node's own label constraint has to be applied here.
        let counts = self.retain_peers_with_labels(counts, tgt_np.label_alternatives());

        let _ = columns; // column names are the caller's ResultSet wrap
        Ok(Some(self.histogram_counts_to_rows(
            &counts,
            with_clause,
            group_var,
            group_key_indices,
            count_indices,
        )?))
    }

    /// Result assembly for [`Self::try_fast_with_aggregate_via_histogram`]:
    /// turn per-peer counts into projected rows and apply the `WITH … WHERE`
    /// filter. Runs once, after the counting sweep.
    fn histogram_counts_to_rows(
        &self,
        counts: &std::collections::HashMap<u32, i64>,
        with_clause: &WithClause,
        group_var: &str,
        group_key_indices: &[usize],
        count_indices: &[usize],
    ) -> Result<Vec<ResultRow>, String> {
        let mut rows: Vec<ResultRow> = Vec::with_capacity(counts.len());
        for (&peer, &count) in counts {
            let node_idx = NodeIndex::new(peer as usize);

            // Build temporary row so group-key expressions (e.g.
            // `c.title`) can resolve via the evaluator.
            let mut tmp_row = ResultRow::new();
            tmp_row
                .node_bindings
                .insert(group_var.to_string(), node_idx);

            let mut projected = Bindings::with_capacity(with_clause.items.len());
            for &idx in group_key_indices {
                let item = &with_clause.items[idx];
                let key = item
                    .alias
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", item.expression));
                let val = self.evaluate_expression(&item.expression, &tmp_row)?;
                projected.insert(key, val);
            }
            for &idx in count_indices {
                let item = &with_clause.items[idx];
                let key = item
                    .alias
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", item.expression));
                projected.insert(key, Value::Int64(count));
            }

            let mut new_row = ResultRow::from_projected(projected);
            new_row
                .node_bindings
                .insert(group_var.to_string(), node_idx);
            rows.push(new_row);
        }

        // Apply WITH WHERE filter (mirrors the slow path's behavior so
        // `count(h) > 5` etc. still work).
        if let Some(ref where_clause) = with_clause.where_clause {
            let folded = self.fold_constants_pred(&where_clause.predicate);
            self.retain_rows_matching(&mut rows, &folded)?;
        }

        Ok(rows)
    }

    /// Project a fused `WITH … count(…)` stage's per-group counts into result
    /// rows.
    ///
    /// Split out of `execute_fused_match_with_aggregate` to keep that operator
    /// under the source-quality complexity ceiling; the body is that
    /// operator's Phase 3 loop verbatim. Row construction uses the executor's
    /// expression evaluator, which isn't trivially parallelisable; the per-row
    /// work is tiny next to the count phase, so leaving it sequential is fine.
    fn project_with_aggregate_rows(
        &self,
        counts: Vec<(NodeIndex, i64)>,
        with_clause: &WithClause,
        group_var: &str,
        group_key_indices: &[usize],
        count_indices: &[usize],
    ) -> Result<Vec<ResultRow>, String> {
        let mut result_rows = Vec::with_capacity(counts.len());

        for (node_idx, match_count) in counts {
            // Skip nodes with 0 matches (MATCH semantics — no outer join)
            if match_count == 0 {
                continue;
            }

            let mut tmp_row = ResultRow::new();
            tmp_row
                .node_bindings
                .insert(group_var.to_string(), node_idx);

            let mut projected = Bindings::with_capacity(with_clause.items.len());

            for &idx in group_key_indices {
                let item = &with_clause.items[idx];
                let key = item
                    .alias
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", item.expression));
                let val = self.evaluate_expression(&item.expression, &tmp_row)?;
                projected.insert(key, val);
            }

            for &idx in count_indices {
                let item = &with_clause.items[idx];
                let key = item
                    .alias
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", item.expression));
                projected.insert(key, Value::Int64(match_count));
            }

            let mut new_row = ResultRow::from_projected(projected);
            new_row
                .node_bindings
                .insert(group_var.to_string(), node_idx);
            result_rows.push(new_row);
        }

        Ok(result_rows)
    }

    /// Emit one aggregate's value for a fused node-scan group from its
    /// running `InlineAccumulators`.
    ///
    /// Split out of `execute_fused_node_scan_aggregate` to keep that
    /// operator under the source-quality complexity ceiling; the body is
    /// that operator's per-aggregate `match` verbatim. `ai` is the
    /// aggregate's slot in `acc`, and `first_node_idx` the group's
    /// representative node — bound to `node_var` for the interpreter
    /// fallback that handles aggregates the accumulators do not model.
    fn inline_accumulator_value(
        &self,
        item: &ReturnItem,
        acc: &InlineAccumulators,
        ai: usize,
        node_var: &str,
        first_node_idx: NodeIndex,
    ) -> Result<Value, String> {
        Ok(match &item.expression {
            Expression::FunctionCall {
                name,
                args,
                distinct,
            } => {
                if *distinct {
                    // count(DISTINCT …): number of distinct non-null values.
                    Value::Int64(
                        acc.distinct_sets[ai]
                            .as_ref()
                            .map(|s| s.len() as i64)
                            .unwrap_or(0),
                    )
                } else {
                    match name.as_str() {
                        "count" => Value::Int64(acc.counts[ai]),
                        "sum" => {
                            // Zero *numeric* values sums to Int64(0) —
                            // the same answer the materialized path
                            // gives when `collect_numeric_values` comes
                            // back empty.
                            if acc.numeric_counts[ai] == 0 {
                                Value::Int64(0)
                            } else if acc.sum_was_int[ai] {
                                Value::Int64(acc.integer_sums[ai].finish()?)
                            } else {
                                Value::Float64(acc.sums[ai])
                            }
                        }
                        "avg" | "mean" | "average" => {
                            // Divide by the numeric count, not the
                            // non-null count: a single string cell in
                            // an otherwise numeric property must not
                            // drag the average down (it contributes
                            // nothing to `sums`).
                            if acc.numeric_counts[ai] == 0 {
                                Value::Null
                            } else {
                                Value::Float64(
                                    acc.sums[ai] / acc.numeric_counts[ai] as f64,
                                )
                            }
                        }
                        "min" => acc.mins[ai].clone().unwrap_or(Value::Null),
                        "max" => acc.maxs[ai].clone().unwrap_or(Value::Null),
                        // Unsupported aggregate — fall back to evaluate. An
                        // argument-less call cannot reach here (the parser
                        // rejects zero-argument aggregates) and indexing blind
                        // would abort the host process, so it yields Null.
                        _ if args.is_empty() => Value::Null,
                        _ => {
                            let mut tmp_row = ResultRow::new();
                            tmp_row
                                .node_bindings
                                .insert(node_var.to_string(), first_node_idx);
                            self.evaluate_expression(&args[0], &tmp_row)?
                        }
                    }
                }
            }
            _ => Value::Null,
        })
    }

    /// Resolve the peer-count histogram a fused property-grouped
    /// aggregate can count from, or `None` when the pattern shape does
    /// not qualify and the node-centric counter must run instead.
    ///
    /// Split out of `execute_fused_match_return_aggregate` to keep that
    /// operator under the source-quality complexity ceiling; the body is
    /// that operator's `peer_counts` expression verbatim; the conditions it
    /// checks are documented at the call site.
    fn fused_peer_counts(
        &self,
        pattern: &crate::graph::core::pattern_matching::Pattern,
        group_elem_idx: usize,
        distinct_count: bool,
        peer_counts_worthwhile: bool,
    ) -> Result<Option<Arc<HashMap<u32, i64>>>, String> {
        Ok(if !distinct_count
            && pattern.elements.len() == 3
            && peer_counts_worthwhile
            && self.graph_filter().is_none()
            && (self.graph.graph.is_memory() || self.graph.graph.is_mapped())
        {
            let edge = match &pattern.elements[1] {
                PatternElement::Edge(edge)
                    if edge.var_length.is_none()
                        && edge.connection_types.is_none()
                        && edge.properties.as_ref().is_none_or(|props| props.is_empty())
                        && edge.edge_filter.is_none() =>
                {
                    Some(edge)
                }
                _ => None,
            };
            let other_elem_idx = if group_elem_idx == 0 { 2 } else { 0 };
            let other = match &pattern.elements[other_elem_idx] {
                PatternElement::Node(node)
                    if !node.multi_label_constrained()
                        && node.properties.as_ref().is_none_or(|props| props.is_empty()) =>
                {
                    Some(node)
                }
                _ => None,
            };

            if let (Some(edge), Some(other), Some(conn_type)) =
                (edge, other, edge.and_then(|edge| edge.connection_type.as_ref()))
            {
                let group_is_target = matches!(
                    (group_elem_idx, edge.direction),
                    (2, EdgeDirection::Outgoing) | (0, EdgeDirection::Incoming)
                );
                let group_is_source = matches!(
                    (group_elem_idx, edge.direction),
                    (0, EdgeDirection::Outgoing) | (2, EdgeDirection::Incoming)
                );
                let other_type_guaranteed = match other.node_type.as_deref() {
                    None => true,
                    Some(expected) => self
                        .graph
                        .connection_type_metadata
                        .get(conn_type)
                        .is_some_and(|info| {
                            let endpoint_types = if group_is_target {
                                &info.source_types
                            } else {
                                &info.target_types
                            };
                            endpoint_types.len() == 1 && endpoint_types.contains(expected)
                        }),
                };
                if (group_is_target || group_is_source) && other_type_guaranteed {
                    let conn_key = InternedKey::from_str(conn_type);
                    let direction = if group_is_target {
                        Direction::Outgoing
                    } else {
                        Direction::Incoming
                    };
                    Some(match self
                        .graph
                        .graph
                        .cached_edge_counts_grouped_by_peer(
                            conn_key,
                            direction,
                            self.deadline,
                        )?
                    {
                        Some(counts) => counts,
                        None => Arc::new(self.graph.graph.count_edges_grouped_by_peer(
                            conn_key,
                            direction,
                            self.deadline,
                        )?),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        })
    }
}

/// The query-shape half of `execute_fused_match_return_aggregate`, resolved
/// once per query before the row loop: which variable groups, which pattern
/// end it binds to, and which RETURN items are keys vs aggregates.
struct FusedAggregateShape<'q> {
    group_var: &'q str,
    group_elem_idx: usize,
    group_key_indices: Vec<usize>,
    count_indices: Vec<usize>,
}

fn fused_aggregate_shape<'q>(
    pattern: &'q Pattern,
    return_clause: &'q ReturnClause,
) -> Result<FusedAggregateShape<'q>, String> {
    let first_var = match &pattern.elements[0] {
        PatternElement::Node(np) => np.variable.as_ref(),
        _ => return Err("FusedMatchReturnAggregate: expected node pattern".into()),
    };
    let last_elem_idx = pattern.elements.len() - 1;
    let second_var = match &pattern.elements[last_elem_idx] {
        PatternElement::Node(np) => np.variable.as_ref(),
        _ => return Err("FusedMatchReturnAggregate: expected node pattern".into()),
    };

    // The planner guarantees all non-aggregate items reference the same variable.
    let group_var: &str = {
        let mut gv = None;
        for item in &return_clause.items {
            if !is_aggregate_expression(&item.expression) {
                gv = match &item.expression {
                    Expression::PropertyAccess { variable, .. } => Some(variable.as_str()),
                    Expression::Variable(v) => Some(v.as_str()),
                    _ => None,
                };
                break;
            }
        }
        gv.ok_or("FusedMatchReturnAggregate: no group-by variable found")?
    };

    let group_elem_idx = if first_var.is_some_and(|v| v == group_var) {
        0
    } else if second_var.is_some_and(|v| v == group_var) {
        last_elem_idx
    } else {
        return Err("FusedMatchReturnAggregate: group variable not in pattern".into());
    };

    let mut group_key_indices = Vec::new();
    let mut count_indices = Vec::new();
    for (i, item) in return_clause.items.iter().enumerate() {
        if is_aggregate_expression(&item.expression) {
            count_indices.push(i);
        } else {
            group_key_indices.push(i);
        }
    }
    Ok(FusedAggregateShape {
        group_var,
        group_elem_idx,
        group_key_indices,
        count_indices,
    })
}

/// The WITH's group-by variable: the first non-aggregate item that projects
/// a variable directly (`w`) or one of its properties (`w.name`); both shapes
/// resolve to the same group key.
fn fused_with_group_var(with_clause: &WithClause) -> Result<&str, String> {
    with_clause
        .items
        .iter()
        .filter(|item| !is_aggregate_expression(&item.expression))
        .find_map(|item| match &item.expression {
            Expression::Variable(v) => Some(v.as_str()),
            Expression::PropertyAccess { variable, .. } => Some(variable.as_str()),
            _ => None,
        })
        .ok_or_else(|| "FusedMatchWithAggregate: no group-by variable found".to_string())
}

/// Trim a fused aggregate's per-group counts to the planner's absorbed
/// `ORDER BY <count_alias> {DESC|ASC} LIMIT k`, dropping empty groups.
///
/// Split out of `execute_fused_match_with_aggregate` to keep that operator
/// under the source-quality complexity ceiling; the body is that operator's
/// Phase 2.5 block verbatim. Trimming happens *before* row construction
/// because property evaluation per row is the tail cost (each
/// `evaluate_expression` does a few mmap reads); skipping it for non-winners
/// is the whole point of pushing the top-K hint into the fused stage.
fn trim_counts_to_top_k(
    counts: Vec<(NodeIndex, i64)>,
    top_k: Option<&AggregateTopK>,
) -> Vec<(NodeIndex, i64)> {
    if let Some(tk) = top_k {
        let mut filtered: Vec<(NodeIndex, i64)> =
            counts.into_iter().filter(|&(_, c)| c > 0).collect();
        if tk.descending {
            filtered.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        } else {
            filtered.sort_unstable_by_key(|a| a.1);
        }
        filtered.truncate(tk.limit);
        filtered
    } else {
        counts
    }
}

/// Phase 1 of [`CypherExecutor::execute_fused_match_with_aggregate`]: pull the
/// group variable's `NodeIndex` out of every match row.
///
/// `dedup` is set for the two-MATCH shape, whose M1 executes in full and can
/// therefore bind the group variable once per row it produces. The two clauses
/// JOIN on that variable, so a key M1 bound n times contributes n × (M2
/// matches) rows — the returned multiplicity map carries that n so the counting
/// phase can multiply it back in. Deduplicating without it divided the answer
/// by n (silent wrong answer, fixed 0.17.8). The single-MATCH path executes
/// only the group node's own pattern, which already yields unique nodes.
fn collect_fused_group_keys(
    group_matches: &[crate::graph::core::pattern_matching::PatternMatch],
    group_var: &str,
    dedup: bool,
) -> (Vec<NodeIndex>, std::collections::HashMap<NodeIndex, i64>) {
    let mut group_keys: Vec<NodeIndex> = Vec::with_capacity(group_matches.len());
    let mut multiplicity: std::collections::HashMap<NodeIndex, i64> =
        std::collections::HashMap::new();
    for m in group_matches {
        let node_idx = m.bindings.iter().find_map(|(name, binding)| {
            if name == group_var {
                match binding {
                    MatchBinding::Node { index, .. } | MatchBinding::NodeRef(index) => Some(*index),
                    _ => None,
                }
            } else {
                None
            }
        });
        let Some(node_idx) = node_idx else {
            continue;
        };
        if dedup {
            let seen = multiplicity.entry(node_idx).or_insert(0);
            *seen += 1;
            if *seen > 1 {
                continue;
            }
        }
        group_keys.push(node_idx);
    }
    (group_keys, multiplicity)
}

fn merge_property_group(
    group_index: &mut rustc_hash::FxHashMap<Vec<Value>, usize>,
    groups: &mut Vec<(Vec<Value>, NodeIndex, i64)>,
    key_scratch: &[Value],
    node_idx: NodeIndex,
    match_count: i64,
) -> Result<(), String> {
    let lookup_key = crate::graph::core::filtering::canonical_distinct_keys_slice(key_scratch);
    if let Some(&group_idx) = group_index.get(&*lookup_key) {
        groups[group_idx].2 = groups[group_idx]
            .2
            .checked_add(match_count)
            .ok_or("count overflow while merging property groups")?;
    } else {
        let group_idx = groups.len();
        group_index.insert(lookup_key.into_owned(), group_idx);
        groups.push((key_scratch.to_vec(), node_idx, match_count));
    }
    Ok(())
}

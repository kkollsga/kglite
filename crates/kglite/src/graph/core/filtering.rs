use crate::datatypes::values::{FilterCondition, Value};
use crate::graph::core::fluent_filter::FluentFilter;
use crate::graph::core::iterators::GraphEdgeRef;
use crate::graph::schema::{CurrentSelection, DirGraph, InternedKey, SelectionOperation};
use crate::graph::storage::GraphRead;
use petgraph::graph::NodeIndex;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

const TYPE_FIELD: &str = "type";

pub fn matches_condition(value: &Value, condition: &FilterCondition) -> bool {
    matches_condition_cached(value, condition, &HashMap::new())
}

pub fn matches_condition_cached(
    value: &Value,
    condition: &FilterCondition,
    regex_cache: &HashMap<String, regex::Regex>,
) -> bool {
    match condition {
        FilterCondition::Equals(target) => values_equal(value, target),
        FilterCondition::NotEquals(target) => !values_equal(value, target),
        FilterCondition::GreaterThan(target) => {
            compare_values(value, target) == Some(std::cmp::Ordering::Greater)
        }
        FilterCondition::GreaterThanEquals(target) => {
            matches!(
                compare_values(value, target),
                Some(std::cmp::Ordering::Greater) | Some(std::cmp::Ordering::Equal)
            )
        }
        FilterCondition::LessThan(target) => {
            compare_values(value, target) == Some(std::cmp::Ordering::Less)
        }
        FilterCondition::LessThanEquals(target) => {
            matches!(
                compare_values(value, target),
                Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
            )
        }
        FilterCondition::In(targets) => targets.iter().any(|t| values_equal(value, t)),
        FilterCondition::Between(min, max) => {
            matches!(
                compare_values(value, min),
                Some(std::cmp::Ordering::Greater) | Some(std::cmp::Ordering::Equal)
            ) && matches!(
                compare_values(value, max),
                Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
            )
        }
        FilterCondition::IsNull => matches!(value, Value::Null),
        FilterCondition::IsNotNull => !matches!(value, Value::Null),
        FilterCondition::Contains(target) => match (value, target) {
            (Value::String(s), Value::String(t)) => s.contains(t.as_str()),
            _ => false,
        },
        FilterCondition::StartsWith(target) => match (value, target) {
            (Value::String(s), Value::String(t)) => s.starts_with(t.as_str()),
            _ => false,
        },
        FilterCondition::EndsWith(target) => match (value, target) {
            (Value::String(s), Value::String(t)) => s.ends_with(t.as_str()),
            _ => false,
        },
        FilterCondition::Regex(pattern) => match value {
            Value::String(s) => {
                if let Some(re) = regex_cache.get(pattern) {
                    re.is_match(s)
                } else {
                    regex::Regex::new(pattern)
                        .map(|re| re.is_match(s))
                        .unwrap_or(false)
                }
            }
            _ => false,
        },
        FilterCondition::Not(inner) => !matches_condition_cached(value, inner, regex_cache),
        FilterCondition::All(inner) => inner
            .iter()
            .all(|c| matches_condition_cached(value, c, regex_cache)),
    }
}

/// Whether `condition` holds for a property the node does not carry.
///
/// The graph treats an absent field as null, and only `is_null` accepts it —
/// so this is `matches!(condition, IsNull)` plus the recursion `All` needs
/// (`Not` is deliberately not recursed: `NOT is_not_null` has never matched a
/// missing field here, and this fix does not change that).
pub(crate) fn matches_missing_field(condition: &FilterCondition) -> bool {
    match condition {
        FilterCondition::IsNull => true,
        FilterCondition::All(inner) => inner.iter().all(matches_missing_field),
        _ => false,
    }
}

fn precompile_regex_patterns(
    conditions: &HashMap<String, FilterCondition>,
) -> HashMap<String, regex::Regex> {
    let mut cache = HashMap::new();
    for condition in conditions.values() {
        collect_regex_patterns(condition, &mut cache);
    }
    cache
}

fn collect_regex_patterns(condition: &FilterCondition, cache: &mut HashMap<String, regex::Regex>) {
    match condition {
        FilterCondition::Regex(pattern) if !cache.contains_key(pattern) => {
            if let Ok(re) = regex::Regex::new(pattern) {
                cache.insert(pattern.clone(), re);
            }
        }
        FilterCondition::Not(inner) => collect_regex_patterns(inner, cache),
        FilterCondition::All(inner) => {
            for condition in inner {
                collect_regex_patterns(condition, cache);
            }
        }
        _ => {}
    }
}

/// True-only adapter for matching sites that discard an unknown predicate.
#[inline]
pub(crate) fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, _) | (_, Value::Null) => false,
        (Value::List(_), Value::List(_)) | (Value::Map(_), Value::Map(_)) => {
            predicate_values_equal(a, b) == Some(true)
        }
        _ if is_temporal_text_pair(a, b) => temporal_text_equal(a, b) == Some(true),
        _ => scalar_values_equal(a, b),
    }
}

/// A date or datetime against a string: the pair `=` compares by parsing the
/// string, exactly as `<`/`>` do in [`compare_values`].
#[inline]
fn is_temporal_text_pair(a: &Value, b: &Value) -> bool {
    matches!(
        (a, b),
        (
            Value::DateTime(_) | Value::Timestamp(_) | Value::ZonedDateTime { .. },
            Value::String(_),
        ) | (
            Value::String(_),
            Value::DateTime(_) | Value::Timestamp(_) | Value::ZonedDateTime { .. },
        )
    )
}

/// `=` for an [`is_temporal_text_pair`]: the ordering rule's answer, so `=`,
/// `<>`, `<=` and `>=` agree whenever the string parses. A string that does
/// not parse is another type family, and `=` across families is false
/// (openCypher), exactly as `<` across them is null.
#[inline]
fn temporal_text_equal(a: &Value, b: &Value) -> Option<bool> {
    Some(compare_values(a, b).is_some_and(std::cmp::Ordering::is_eq))
}

/// Whether `s` is text some date or datetime compares with — the strings a
/// membership index must keep for a temporal probe.
pub(crate) fn parses_as_temporal(s: &str) -> bool {
    may_parse_as_temporal(s) && parse_datetime_string(s).is_some()
}

/// A few byte tests that every string [`parses_as_temporal`] passes: it starts
/// with a digit and has a `-` or `/` among its first five bytes, or it is
/// eight digits (`20240315`). The string fast paths (`str_prop_eq`, the column
/// filter's string tests) answer `=` against a stored date with `false`, so a
/// target passing this must take the value route instead — decided per row,
/// so it has to be this cheap.
#[inline]
pub(crate) fn may_parse_as_temporal(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 8
        && bytes[0].is_ascii_digit()
        && (bytes[1..5].iter().any(|b| matches!(b, b'-' | b'/')) || is_basic_iso_date(bytes))
}

/// Cypher predicate equality is recursive and nullable; Value's structural
/// equality remains the identity used by DISTINCT, grouping and storage keys.
pub(crate) fn predicate_values_equal(a: &Value, b: &Value) -> Option<bool> {
    match (a, b) {
        (Value::Null, _) | (_, Value::Null) => None,
        (Value::List(a), Value::List(b)) => {
            if a.len() != b.len() {
                return Some(false);
            }
            all_predicate_equal(a.iter().zip(b).map(|(a, b)| predicate_values_equal(a, b)))
        }
        (Value::Map(a), Value::Map(b)) => {
            if a.len() != b.len() {
                return Some(false);
            }
            all_predicate_equal(a.iter().zip(b.iter()).map(|((ak, av), (bk, bv))| {
                if ak != bk {
                    Some(false)
                } else {
                    predicate_values_equal(av, bv)
                }
            }))
        }
        _ if is_temporal_text_pair(a, b) => temporal_text_equal(a, b),
        _ => Some(scalar_values_equal(a, b)),
    }
}

fn all_predicate_equal(values: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut unknown = false;
    for value in values {
        match value {
            Some(false) => return Some(false),
            None => unknown = true,
            Some(true) => {}
        }
    }
    if unknown {
        None
    } else {
        Some(true)
    }
}

fn scalar_values_equal(a: &Value, b: &Value) -> bool {
    // Preserve scalar coercion and identity-bearing node/relationship/path
    // behavior. Structural NaN identity must not become predicate equality.
    if a == b {
        return !a.contains_nan();
    }
    match (a, b) {
        // Endpoint handles and materialized node values carry the same graph
        // slot; this predicate equivalence does not change structural hashing.
        (Value::NodeRef(id), Value::Node(node)) | (Value::Node(node), Value::NodeRef(id)) => {
            *id == node.id
        }
        (Value::Int64(i), Value::Float64(f)) => cmp_i64_f64(*i, *f).is_eq(),
        (Value::Float64(f), Value::Int64(i)) => cmp_i64_f64(*i, *f).is_eq(),
        // A Python int may arrive as Int64 but be stored as UniqueId.
        (Value::UniqueId(u), Value::Int64(i)) => *i >= 0 && *u as i64 == *i,
        (Value::Int64(i), Value::UniqueId(u)) => *i >= 0 && *i == *u as i64,
        (Value::UniqueId(u), Value::Float64(f)) => cmp_i64_f64(i64::from(*u), *f).is_eq(),
        (Value::Float64(f), Value::UniqueId(u)) => cmp_i64_f64(i64::from(*u), *f).is_eq(),
        // Single-element JSON list compared to plain string (`["Oslo"]` = 'Oslo').
        // `a == b` above already answered plain byte equality.
        (Value::String(x), Value::String(y)) => str_values_equal(x, y),
        // A date-only value equals midnight on that date — the same rule
        // `compare_values` applies to `<`/`>`, and the one CYPHER.md declares
        // for the shared date/datetime rank. Without it `=` and `<=` answered
        // differently for the same pair.
        (Value::DateTime(date), Value::Timestamp(ts))
        | (Value::Timestamp(ts), Value::DateTime(date)) => date.and_hms_opt(0, 0, 0) == Some(*ts),
        // A zoned datetime is its instant; a local datetime is read as UTC (the
        // engine stores every local stamp as one) and a date as its midnight UTC.
        (Value::ZonedDateTime { utc, .. }, Value::Timestamp(ts))
        | (Value::Timestamp(ts), Value::ZonedDateTime { utc, .. }) => utc == ts,
        (Value::ZonedDateTime { utc, .. }, Value::DateTime(date))
        | (Value::DateTime(date), Value::ZonedDateTime { utc, .. }) => {
            date.and_hms_opt(0, 0, 0) == Some(*utc)
        }
        _ => false,
    }
}

/// Normalise `Value::UniqueId(u)` to `Value::Int64(i64::from(u))` recursively
/// inside `List` and `Map`, leaving every other variant untouched.
///
/// `Value::UniqueId` is an internal compact storage form for engine-assigned
/// integer node ids — not a distinct Cypher type — so `DISTINCT`, `GROUP BY`,
/// `UNION`/`INTERSECT`/`EXCEPT`, `UNIQUE`/`NODE KEY`, and
/// `db.property_uniqueness` must treat `UniqueId(n)` and `Int64(n)` as one
/// value while keeping `Int64` vs `Float64` (`1` vs `1.0`) distinct.
#[inline]
pub(crate) fn canonical_distinct_key(value: Value) -> Value {
    match value {
        Value::UniqueId(u) => Value::Int64(i64::from(u)),
        Value::List(items) if items.iter().any(contains_unique_id) => {
            Value::List(items.into_iter().map(canonical_distinct_key).collect())
        }
        Value::Map(map) if map.iter().any(|(_, v)| contains_unique_id(v)) => Value::Map(
            map.into_iter()
                .map(|(k, v)| (k, canonical_distinct_key(v)))
                .collect(),
        ),
        other => other,
    }
}

#[inline]
pub(crate) fn canonical_distinct_key_ref(value: &Value) -> std::borrow::Cow<'_, Value> {
    if contains_unique_id(value) {
        std::borrow::Cow::Owned(canonical_distinct_key(value.clone()))
    } else {
        std::borrow::Cow::Borrowed(value)
    }
}

#[inline]
pub(crate) fn canonical_distinct_keys(values: &[Value]) -> Vec<Value> {
    values
        .iter()
        .map(|v| canonical_distinct_key_ref(v).into_owned())
        .collect()
}

/// Zero-allocation slice lookup helper for `Vec<Value>`-keyed group tables:
/// borrows `values` directly when no element carries a `Value::UniqueId`.
#[inline]
pub(crate) fn canonical_distinct_keys_slice(values: &[Value]) -> std::borrow::Cow<'_, [Value]> {
    if values.iter().any(contains_unique_id) {
        std::borrow::Cow::Owned(canonical_distinct_keys(values))
    } else {
        std::borrow::Cow::Borrowed(values)
    }
}

#[inline]
pub(crate) fn contains_unique_id(value: &Value) -> bool {
    match value {
        Value::UniqueId(_) => true,
        Value::List(items) => items.iter().any(contains_unique_id),
        Value::Map(map) => map.iter().any(|(_, v)| contains_unique_id(v)),
        _ => false,
    }
}

/// Alternate integer `Value` spelling for probing raw `Value`-keyed indexes
/// (`UniqueId(u)` ↔ `Int64(u)` when `0 <= i <= u32::MAX`).
#[inline]
pub(crate) fn alt_int_value_spelling(value: &Value) -> Option<Value> {
    match value {
        Value::UniqueId(u) => Some(Value::Int64(i64::from(*u))),
        Value::Int64(i) => u32::try_from(*i).ok().map(Value::UniqueId),
        _ => None,
    }
}

/// [`values_equal`] restricted to two strings: byte equality **plus** its
/// single-element-JSON-list equivalence (`["Oslo"] = 'Oslo'`).
///
/// The one implementation of that rule, deliberately: it is reachable through
/// `values_equal`, the pattern matcher's `str_field_test`, the compiled scan's
/// `StrOp` predicates and the storage layer's `str_prop_eq` byte fast path, and
/// a copy drifted — `str_prop_eq` answered a bare `n.tag = 'Oslo'` with a plain
/// `==`, so a row storing `'["Oslo"]'` satisfied neither `=` nor `<>` while
/// `IN ['Oslo']` matched it.
///
/// The JSON arm needs a `[` on one side, so one byte test rules it out for
/// every ordinary string — this runs on every row of a scan.
#[inline]
pub(crate) fn str_values_equal(a: &str, b: &str) -> bool {
    a == b
        || ((a.starts_with('[') || b.starts_with('['))
            && (json_single_element_string(a) == Some(b)
                || json_single_element_string(b) == Some(a)))
}

/// The inner text of a single-element JSON string list (`["Oslo"]` → `Oslo`),
/// or `None` when `s` is not of that shape.
///
/// The four delimiter bytes must not overlap, which is why the length guard
/// is `>= 4`: `["]` satisfies both `starts_with("[\"")` and `ends_with("\"]")`
/// on the same three bytes, and the earlier open-coded slice
/// (`&s[2..s.len() - 2]`) panicked on it — a reachable engine panic from a
/// plain `RETURN '["]' IN ['x']`.
#[inline]
pub(crate) fn json_single_element_string(s: &str) -> Option<&str> {
    (s.len() >= 4 && s.starts_with("[\"") && s.ends_with("\"]")).then(|| &s[2..s.len() - 2])
}

pub fn compare_values(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (Value::Null, Value::Null) => Some(std::cmp::Ordering::Equal),
        (Value::Null, _) => Some(std::cmp::Ordering::Less),
        (_, Value::Null) => Some(std::cmp::Ordering::Greater),

        (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
        (Value::Int64(a), Value::Int64(b)) => Some(a.cmp(b)),
        (Value::Float64(a), Value::Float64(b)) => a.partial_cmp(b),
        (Value::Int64(a), Value::Float64(b)) => (!b.is_nan()).then(|| cmp_i64_f64(*a, *b)),
        (Value::Float64(a), Value::Int64(b)) => {
            (!a.is_nan()).then(|| cmp_i64_f64(*b, *a).reverse())
        }
        (Value::UniqueId(a), Value::UniqueId(b)) => Some(a.cmp(b)),
        (Value::UniqueId(u), Value::Int64(i)) => (*u as i64).partial_cmp(i),
        (Value::Int64(i), Value::UniqueId(u)) => i.partial_cmp(&(*u as i64)),
        (Value::UniqueId(u), Value::Float64(f)) => {
            (!f.is_nan()).then(|| cmp_i64_f64(i64::from(*u), *f))
        }
        (Value::Float64(f), Value::UniqueId(u)) => {
            (!f.is_nan()).then(|| cmp_i64_f64(i64::from(*u), *f).reverse())
        }
        (Value::DateTime(a), Value::DateTime(b)) => Some(a.cmp(b)),
        (Value::Boolean(a), Value::Boolean(b)) => Some(a.cmp(b)),
        (Value::DateTime(date), Value::String(s)) => {
            parse_date_string(s).map(|parsed| date.cmp(&parsed))
        }
        (Value::String(s), Value::DateTime(date)) => {
            parse_date_string(s).map(|parsed| parsed.cmp(date))
        }
        (Value::Timestamp(a), Value::Timestamp(b)) => Some(a.cmp(b)),
        // Times of day order among their own kind only: a LocalTime has no
        // offset to compare with a Time, and neither has a date.
        (Value::LocalTime(a), Value::LocalTime(b)) => Some(a.cmp(b)),
        (Value::Time { .. }, Value::Time { .. }) => Some(a.cmp(b)),
        // Zoned datetimes order by instant, against a local datetime read as UTC
        // and a date as its midnight UTC.
        (Value::ZonedDateTime { utc: a, .. }, Value::ZonedDateTime { utc: b, .. })
        | (Value::ZonedDateTime { utc: a, .. }, Value::Timestamp(b)) => Some(a.cmp(b)),
        (Value::Timestamp(a), Value::ZonedDateTime { utc: b, .. }) => Some(a.cmp(b)),
        (Value::ZonedDateTime { utc, .. }, Value::DateTime(d)) => {
            d.and_hms_opt(0, 0, 0).map(|midnight| utc.cmp(&midnight))
        }
        (Value::DateTime(d), Value::ZonedDateTime { utc, .. }) => {
            d.and_hms_opt(0, 0, 0).map(|midnight| midnight.cmp(utc))
        }
        (Value::ZonedDateTime { utc, .. }, Value::String(s)) => {
            parse_datetime_string(s).map(|p| utc.cmp(&p))
        }
        (Value::String(s), Value::ZonedDateTime { utc, .. }) => {
            parse_datetime_string(s).map(|p| p.cmp(utc))
        }
        // A date-only value compares as midnight on that date.
        (Value::Timestamp(a), Value::DateTime(b)) => b.and_hms_opt(0, 0, 0).map(|bt| a.cmp(&bt)),
        (Value::DateTime(a), Value::Timestamp(b)) => a.and_hms_opt(0, 0, 0).map(|at| at.cmp(b)),
        (Value::Timestamp(ts), Value::String(s)) => parse_datetime_string(s).map(|p| ts.cmp(&p)),
        (Value::String(s), Value::Timestamp(ts)) => parse_datetime_string(s).map(|p| p.cmp(ts)),
        _ => None,
    }
}

/// Cypher's three-valued answer for `a <op> b`, where `keep` names the
/// orderings the operator accepts.
///
/// `compare_values` returns `None` for two unrelated reasons and every caller
/// used to read both as `false`:
///
/// * **No ordering rule relates these two types** (`1 < 'a'`, `[1] < 2`; two lists
///   order through `list_ordering`). openCypher makes that `null`, so `NOT (a < b)` is `null`
///   too and keeps no row. Collapsing it to `false` made `NOT` manufacture
///   `true` and `AND` absorb to `false`.
/// * **A NaN operand.** The pair *has* an ordering rule — both sides are
///   numbers — and IEEE/Neo4j answer `false` for every comparison against NaN,
///   not `null`. CYPHER.md's ordering section already declares NaN a sortable
///   number, and `total_order` places it above every other one.
///
/// Both operands being numeric is exactly the second case: `compare_values`
/// orders every other numeric pairing, so a NaN is the only thing that can
/// have declined it.
///
/// Sorting does not come through here — `ORDER BY`, `min`/`max` and grouping
/// use the *total* order below, which must place every pair. See the module
/// note under "Total ordering".
#[inline]
pub fn ordering_matches(
    a: &Value,
    b: &Value,
    keep: impl Fn(std::cmp::Ordering) -> bool,
) -> Option<bool> {
    if let (Value::List(a), Value::List(b)) = (a, b) {
        return list_ordering(a, b).map(keep);
    }
    match compare_values(a, b) {
        Some(ordering) => Some(keep(ordering)),
        None if is_numeric(a) && is_numeric(b) => Some(false),
        None => None,
    }
}

/// Lexicographic order of two lists under Cypher's three-valued logic.
///
/// The first element pair that differs decides (`[1, 2] < [3, null]` is true
/// without reading the `null`); a pair that cannot be ordered — a `null` on
/// either side, unrelated types, a NaN — leaves the whole comparison unknown;
/// when every shared position is equal the longer list is greater, so
/// `[1, null] >= [1]` is true.
fn list_ordering(a: &[Value], b: &[Value]) -> Option<std::cmp::Ordering> {
    for (x, y) in a.iter().zip(b) {
        let ordering = match (x, y) {
            (Value::Null, _) | (_, Value::Null) => return None,
            (Value::List(x), Value::List(y)) => list_ordering(x, y)?,
            _ => compare_values(x, y)?,
        };
        if ordering != std::cmp::Ordering::Equal {
            return Some(ordering);
        }
    }
    Some(a.len().cmp(&b.len()))
}

/// Whether `compare_values` has an ordering rule for this value against every
/// other numeric variant.
#[inline]
fn is_numeric(v: &Value) -> bool {
    matches!(v, Value::Int64(_) | Value::Float64(_) | Value::UniqueId(_))
}

// ── Total ordering ──────────────────────────────────────────────────────────
//
// Filtering calls `compare_values`; sorting calls `total_order`. Nothing calls
// both for the same decision, and the split is load-bearing:
//
// * **Comparison is partial.** `WHERE n.a < n.b` with a string on one side and
//   a number on the other must produce **no row** — Cypher's three-valued
//   logic, where a cross-type `<` is `null`. `compare_values` encodes that by
//   returning `None`, and every filter, `WHERE` predicate, index probe and
//   `Between` bound goes through it. Only the Cypher operators need the
//   `null`/`false` distinction that `None` conflates, so they read it through
//   `ordering_matches` above; the positive-only consumers (pattern property
//   matchers, index probes, the fluent `FilterCondition`) drop the row either
//   way and stay two-valued deliberately.
// * **Ordering is total.** `ORDER BY` must place *every* pair, and an
//   intransitive comparator makes `slice::sort_by` abort the process with
//   "user-provided comparison function does not correctly implement a total
//   order". `total_order` therefore never says "unknown": values of different
//   type families are ordered by their *type*, following Neo4j 5.

/// Ascending cross-type rank — every value of a lower rank sorts before every
/// value of a higher rank, and values of the same rank are ordered by
/// [`total_order`]'s per-rank rules.
///
/// The sequence is Neo4j 5's documented ORDER BY ordering,
/// `Map < Node < Relationship < List < Path < temporal < String < Boolean <
/// Number < NULL`, mapped onto KGLite's `Value` variants. Three variants have
/// no Neo4j counterpart in that list and take a deliberate slot:
///
/// | rank | variants | note |
/// |------|----------|------|
/// | 0 | `Map` | |
/// | 1 | `Node` | |
/// | 2 | `NodeRef` | KGLite-only: the transient node handle used between WITH/UNWIND stages, ranked next to the `Node` it materialises into |
/// | 3 | `Relationship` | |
/// | 4 | `List` | |
/// | 5 | `Path` | |
/// | 6 | `DateTime`, `Timestamp`, `ZonedDateTime` | one rank, not three: a date compares as midnight on that date and a zoned datetime as its UTC instant, so a column mixing them still orders chronologically |
/// | 7 | `LocalTime` | |
/// | 8 | `Time` | ordered by its UTC reading, offsets ignored |
/// | 9 | `Duration` | last of Neo4j's temporal group |
/// | 10 | `Point` | KGLite-only slot: after the temporal group, before `String` |
/// | 11 | `String` | |
/// | 12 | `Boolean` | |
/// | 13 | `UniqueId`, `Int64`, `Float64` | one numeric rank — numbers compare *numerically* across the three, never by variant |
/// | 14 | `Null` | NULL last ascending / first descending, per Neo4j |
///
/// `ORDER BY` never reaches the NULL rank:
/// [`SortSpec`](crate::graph::languages::cypher::executor::ordering::SortSpec)
/// places NULLs by the clause's explicit or default `NULLS FIRST/LAST`. The
/// rank still defines NULL so the order is total for every other caller.
#[inline]
fn type_rank(v: &Value) -> u8 {
    match v {
        Value::Map(_) => 0,
        Value::Node(_) => 1,
        Value::NodeRef(_) => 2,
        Value::Relationship(_) => 3,
        Value::List(_) => 4,
        Value::Path(_) => 5,
        Value::DateTime(_) | Value::Timestamp(_) | Value::ZonedDateTime { .. } => 6,
        Value::LocalTime(_) => 7,
        Value::Time { .. } => 8,
        Value::Duration { .. } => 9,
        Value::Point { .. } => 10,
        Value::String(_) => 11,
        Value::Boolean(_) => 12,
        Value::UniqueId(_) | Value::Int64(_) | Value::Float64(_) => 13,
        Value::Null => 14,
    }
}

/// The total order over `Value` — the single definition of ORDER BY's row
/// order and of which value `min()` / `max()` keep.
///
/// Total over every pair, including pairs of different types — see the module
/// note above for why filtering must keep using [`compare_values`] instead.
pub fn total_order(a: &Value, b: &Value) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let rank = type_rank(a);
    let other = type_rank(b);
    if rank != other {
        return rank.cmp(&other);
    }
    match (a, b) {
        (Value::String(x), Value::String(y)) => x.cmp(y),
        (Value::Boolean(x), Value::Boolean(y)) => x.cmp(y),
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::NodeRef(x), Value::NodeRef(y)) => x.cmp(y),
        (
            Value::DateTime(_) | Value::Timestamp(_) | Value::ZonedDateTime { .. },
            Value::DateTime(_) | Value::Timestamp(_) | Value::ZonedDateTime { .. },
        ) => as_datetime(a).cmp(&as_datetime(b)),
        (Value::LocalTime(_), Value::LocalTime(_)) | (Value::Time { .. }, Value::Time { .. }) => {
            a.cmp(b)
        }
        (
            Value::Duration {
                months: am,
                days: ad,
                seconds: asec,
                nanos: an,
            },
            Value::Duration {
                months: bm,
                days: bd,
                seconds: bsec,
                nanos: bn,
            },
        ) => am
            .cmp(bm)
            .then_with(|| ad.cmp(bd))
            .then_with(|| asec.cmp(bsec))
            .then_with(|| an.cmp(bn)),
        (
            Value::Point {
                lat: alat,
                lon: alon,
            },
            Value::Point {
                lat: blat,
                lon: blon,
            },
        ) => cmp_f64_total(*alat, *blat).then_with(|| cmp_f64_total(*alon, *blon)),
        (Value::List(x), Value::List(y)) => cmp_sequence(x, y),
        (Value::Map(x), Value::Map(y)) => cmp_map(x, y),
        // Graph entities order structurally, and every one of the three is
        // total: `NodeValue`/`RelValue` derive `Ord` with `id` as the leading
        // field, `PathValue` over its `nodes` then `rels` vectors.
        (Value::Node(x), Value::Node(y)) => x.cmp(y),
        (Value::Relationship(x), Value::Relationship(y)) => x.cmp(y),
        (Value::Path(x), Value::Path(y)) => x.cmp(y),
        (
            Value::UniqueId(_) | Value::Int64(_) | Value::Float64(_),
            Value::UniqueId(_) | Value::Int64(_) | Value::Float64(_),
        ) => cmp_numeric(a, b),
        // Unreachable: every rank above has an arm. A new `Value` variant that
        // lands here would silently order as "all equal" — total, but wrong —
        // so the debug build (this project's correctness profile) fails loudly.
        _ => {
            debug_assert!(
                false,
                "total_order: same-rank pair with no arm: {a:?} vs {b:?}"
            );
            Ordering::Equal
        }
    }
}

/// The instant a temporal value sorts at: a date is midnight on that date, a
/// zoned datetime its UTC instant.
#[inline]
fn as_datetime(v: &Value) -> chrono::NaiveDateTime {
    match v {
        Value::Timestamp(t) => *t,
        Value::ZonedDateTime { utc, .. } => *utc,
        Value::DateTime(d) => d.and_time(chrono::NaiveTime::MIN),
        _ => chrono::NaiveDateTime::MIN,
    }
}

/// `f64` order with NaN placed above every other number (and equal to itself),
/// so floats — and the coordinates inside `Point` — are totally ordered.
/// `-0.0` and `0.0` compare `Equal`, matching numeric equality.
#[inline]
pub(crate) fn cmp_f64_total(a: f64, b: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match a.partial_cmp(&b) {
        Some(ordering) => ordering,
        None => match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            _ => Ordering::Less,
        },
    }
}

/// Exact `i64` vs `f64` comparison — no `as f64` on the integer.
///
/// The lossy form is not merely imprecise, it is **intransitive**: past 2^53
/// two different `i64`s round to one `f64`, so each compares `Equal` to that
/// float while comparing `Less`/`Greater` to each other, which is exactly the
/// shape that aborts a sort.
#[inline]
pub(crate) fn cmp_i64_f64(i: i64, f: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if f.is_nan() {
        // NaN sorts above every number, so every integer is below it.
        return Ordering::Less;
    }
    let truncated = f.trunc();
    // 2^63 is exactly representable; i64::MAX is not, so compare against the
    // power of two and treat anything at or beyond it as out of `i64` range.
    if truncated >= 9_223_372_036_854_775_808.0 {
        return Ordering::Less;
    }
    if truncated < -9_223_372_036_854_775_808.0 {
        return Ordering::Greater;
    }
    match i.cmp(&(truncated as i64)) {
        Ordering::Equal => {
            let fraction = f - truncated;
            if fraction > 0.0 {
                Ordering::Less
            } else if fraction < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        ordering => ordering,
    }
}

/// Numeric comparison across `UniqueId`/`Int64`/`Float64`, exact in both
/// directions. Callers have already established that both sides are numeric.
#[inline]
fn cmp_numeric(a: &Value, b: &Value) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    #[inline]
    fn as_int(v: &Value) -> Option<i64> {
        match v {
            Value::Int64(i) => Some(*i),
            Value::UniqueId(u) => Some(i64::from(*u)),
            _ => None,
        }
    }
    match (as_int(a), as_int(b)) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(x), None) => match b {
            Value::Float64(f) => cmp_i64_f64(x, *f),
            _ => Ordering::Equal,
        },
        (None, Some(y)) => match a {
            Value::Float64(f) => cmp_i64_f64(y, *f).reverse(),
            _ => Ordering::Equal,
        },
        (None, None) => match (a, b) {
            (Value::Float64(x), Value::Float64(y)) => cmp_f64_total(*x, *y),
            _ => Ordering::Equal,
        },
    }
}

/// Element-wise list order, shorter-is-less on a common prefix — Neo4j's
/// dictionary order for lists.
fn cmp_sequence(a: &[Value], b: &[Value]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ordering = total_order(x, y);
        if ordering != std::cmp::Ordering::Equal {
            return ordering;
        }
    }
    a.len().cmp(&b.len())
}

/// Map order: entries in key order, comparing key then value, shorter-is-less.
fn cmp_map(a: &crate::datatypes::PropMap, b: &crate::datatypes::PropMap) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let mut left = a.iter();
    let mut right = b.iter();
    loop {
        match (left.next(), right.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some((key_a, val_a)), Some((key_b, val_b))) => {
                let ordering = key_a.cmp(key_b).then_with(|| total_order(val_a, val_b));
                if ordering != Ordering::Equal {
                    return ordering;
                }
            }
        }
    }
}

/// Full ISO `YYYY-MM-DDTHH:MM:SS`, falling back to a bare date at midnight.
pub(crate) fn parse_datetime_string(s: &str) -> Option<chrono::NaiveDateTime> {
    chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S")
        .ok()
        .or_else(|| parse_date_string(s).and_then(|d| d.and_hms_opt(0, 0, 0)))
}

/// The date text compares as: ISO `2024-03-15`, `2024/03/15`, `15-03-2024`,
/// `03/15/2024`, and the ISO basic form `20240315` (exactly eight digits —
/// the spelling `date()`, `valid_at` and the loaders already read).
pub(crate) fn parse_date_string(s: &str) -> Option<chrono::NaiveDate> {
    use chrono::NaiveDate;
    if is_basic_iso_date(s.as_bytes()) {
        return crate::graph::blueprint::typing::scalar::parse_basic_date(s);
    }
    NaiveDate::parse_from_str(s, "%Y-%m-%d")
        .or_else(|_| NaiveDate::parse_from_str(s, "%Y/%m/%d"))
        .or_else(|_| NaiveDate::parse_from_str(s, "%d-%m-%Y"))
        .or_else(|_| NaiveDate::parse_from_str(s, "%m/%d/%Y"))
        .ok()
}

#[inline]
fn is_basic_iso_date(bytes: &[u8]) -> bool {
    bytes.len() == 8 && bytes.iter().all(u8::is_ascii_digit)
}

/// The nodes of `nodes` that hold `property == target_value`, taken from the
/// per-type equality indexes, or `None` when no index can answer for the
/// input and the caller must keep looking.
///
/// **Every** type present must be index-answerable before the indexes replace
/// the scan. The input is an arbitrary node set, not one type's members, and
/// taking the first indexed type's hits alone dropped every matching node of
/// the others — now visibly, since a covered value-miss is an empty answer
/// rather than a fall-through to the next type.
///
/// `input_is_one_full_type` says the input is exactly one node type's full
/// membership, in which case the index result is already a subset of it and
/// the O(N) membership intersection is skipped.
fn indexed_equality_candidates(
    graph: &DirGraph,
    nodes: &[NodeIndex],
    node_types: &HashSet<&str>,
    input_is_one_full_type: bool,
    property: &str,
    target_value: &Value,
) -> Option<Vec<NodeIndex>> {
    if !node_types
        .iter()
        .all(|node_type| graph.index_answers_point_lookup(node_type, property))
    {
        return if property == "id" {
            id_index_candidates(
                graph,
                nodes,
                node_types,
                input_is_one_full_type,
                target_value,
            )
        } else {
            None
        };
    }
    let mut matching_nodes: Vec<NodeIndex> = Vec::new();
    for node_type in node_types {
        matching_nodes.extend(graph.lookup_by_index(node_type, property, target_value)?);
    }
    if input_is_one_full_type {
        return Some(matching_nodes);
    }
    let indexed_set: HashSet<_> = matching_nodes.iter().copied().collect();
    let original_set: HashSet<_> = nodes.iter().copied().collect();
    Some(indexed_set.intersection(&original_set).copied().collect())
}

/// The nodes of `nodes` whose `id` equals `target`, taken from the per-type id
/// indexes instead of a scan, or `None` when the scan must answer.
///
/// `id` is not a property index, so [`indexed_equality_candidates`] never
/// covers it and `where({"id": x})` read every candidate's id. The id index
/// normalizes numeric spellings and prefixes more loosely than `=` does, so
/// every hit is re-checked with [`values_equal`] before it is returned; the
/// target kinds admitted are integer and string, and `id_filter_tests` pins
/// that the answer equals the scan's for each. The index is used only where it costs nothing to
/// have — already built for every type present, or the input is one type's
/// full membership, where building it is the same O(N) the scan would spend
/// and is then reused by the next lookup.
fn id_index_candidates(
    graph: &DirGraph,
    nodes: &[NodeIndex],
    node_types: &HashSet<&str>,
    input_is_one_full_type: bool,
    target: &Value,
) -> Option<Vec<NodeIndex>> {
    if !matches!(
        target,
        Value::Int64(_) | Value::UniqueId(_) | Value::String(_)
    ) {
        return None;
    }
    if !input_is_one_full_type
        && !node_types
            .iter()
            .all(|node_type| graph.id_indices.contains_key(node_type))
    {
        return None;
    }
    let mut hits: Vec<NodeIndex> = Vec::new();
    for node_type in node_types {
        if let Some(idx) = graph.lookup_by_id_readonly(node_type, target) {
            hits.push(idx);
        }
        // The index holds one node per id. A type with repeated ids (a data
        // error, reported at load) has fewer index entries than nodes and a
        // scan finds every copy, so only a one-node-per-id type may be
        // answered from the index.
        let nodes_of_type = graph.type_indices.get(node_type).map(|v| v.len());
        if graph.id_indices.editable_len(node_type) != nodes_of_type {
            return None;
        }
    }
    if !input_is_one_full_type {
        hits.retain(|hit| nodes.contains(hit));
    }
    hits.retain(|&hit| {
        graph
            .node_view(hit)
            .and_then(|n| n.get_field_ref("id").map(|v| values_equal(&v, target)))
            .unwrap_or(false)
    });
    Some(hits)
}

fn filter_nodes_by_conditions(
    graph: &DirGraph,
    nodes: Vec<NodeIndex>,
    conditions: &HashMap<String, FilterCondition>,
) -> Vec<NodeIndex> {
    if conditions.len() == 1 {
        if let Some((key, FilterCondition::Equals(Value::String(type_value)))) =
            conditions.iter().next()
        {
            if key == TYPE_FIELD {
                if let Some(type_nodes) = graph.type_indices.get(type_value) {
                    let type_set: HashSet<NodeIndex> = type_nodes.iter().collect();
                    return nodes
                        .into_iter()
                        .filter(|node| type_set.contains(node))
                        .collect();
                }
                return Vec::new();
            }
        }
    }

    // Borrow the type string from the interner — no per-node allocation (this
    // runs for every `where()`, even when no index ultimately applies).
    let node_types: HashSet<&str> = nodes
        .iter()
        .filter_map(|&idx| {
            graph
                .node_view(idx)
                .map(|n| n.node_type_str(&graph.interner))
        })
        .collect();

    // When the input is exactly the full set of a single node type, any index
    // result for that type is already a subset of the input — so we can return
    // it directly and skip building an O(N) membership set for the intersection.
    let full_single_type: Option<&str> = if node_types.len() == 1 {
        let t = *node_types.iter().next().expect("len()==1");
        if graph.type_indices.get(t).map(|v| v.len()) == Some(nodes.len()) {
            Some(t)
        } else {
            None
        }
    } else {
        None
    };

    let equality_conditions: Vec<(&String, &crate::datatypes::values::Value)> = conditions
        .iter()
        .filter_map(|(k, v)| {
            if let FilterCondition::Equals(val) = v {
                Some((k, val))
            } else {
                None
            }
        })
        .collect();

    if equality_conditions.len() >= 2 && node_types.len() == 1 {
        let eq_properties: Vec<String> = equality_conditions
            .iter()
            .map(|(k, _)| (*k).clone())
            .collect();

        for node_type in &node_types {
            if let Some((index_key, is_exact)) =
                graph.find_matching_composite_index(node_type, &eq_properties)
            {
                if is_exact {
                    // Values must be built in the index's own property order.
                    let index_properties = &index_key.1;
                    let values: Vec<crate::datatypes::values::Value> = index_properties
                        .iter()
                        .map(|p| {
                            equality_conditions
                                .iter()
                                .find(|(k, _)| *k == p)
                                .map(|(_, v)| (*v).clone())
                                .unwrap_or(crate::datatypes::values::Value::Null)
                        })
                        .collect();

                    if let Some(matching_nodes) =
                        graph.lookup_by_composite_predicate(node_type, index_properties, &values)
                    {
                        let indexed_set: HashSet<_> = matching_nodes.iter().copied().collect();
                        let original_set: HashSet<_> = nodes.iter().copied().collect();

                        let candidates: Vec<_> =
                            indexed_set.intersection(&original_set).copied().collect();

                        let remaining_conditions: HashMap<_, _> = conditions
                            .iter()
                            .filter(|(k, v)| {
                                !matches!(v, FilterCondition::Equals(_))
                                    || !eq_properties.contains(k)
                            })
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();

                        if remaining_conditions.is_empty() {
                            return candidates;
                        } else {
                            return filter_nodes_by_conditions(
                                graph,
                                candidates,
                                &remaining_conditions,
                            );
                        }
                    }
                }
            }
        }
    }

    for (property, condition) in conditions {
        if let FilterCondition::Equals(target_value) = condition {
            let Some(candidates) = indexed_equality_candidates(
                graph,
                &nodes,
                &node_types,
                full_single_type.is_some(),
                property,
                target_value,
            ) else {
                continue;
            };

            let remaining_conditions: HashMap<_, _> = conditions
                .iter()
                .filter(|(k, _)| *k != property)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();

            if remaining_conditions.is_empty() {
                return candidates;
            } else {
                return filter_nodes_by_conditions(graph, candidates, &remaining_conditions);
            }
        }
    }

    for (property, condition) in conditions {
        let bounds: Option<(std::ops::Bound<&Value>, std::ops::Bound<&Value>)> = match condition {
            FilterCondition::GreaterThan(v) => {
                Some((std::ops::Bound::Excluded(v), std::ops::Bound::Unbounded))
            }
            FilterCondition::GreaterThanEquals(v) => {
                Some((std::ops::Bound::Included(v), std::ops::Bound::Unbounded))
            }
            FilterCondition::LessThan(v) => {
                Some((std::ops::Bound::Unbounded, std::ops::Bound::Excluded(v)))
            }
            FilterCondition::LessThanEquals(v) => {
                Some((std::ops::Bound::Unbounded, std::ops::Bound::Included(v)))
            }
            FilterCondition::Between(lo, hi) => {
                Some((std::ops::Bound::Included(lo), std::ops::Bound::Included(hi)))
            }
            _ => None,
        };

        if let Some((lower, upper)) = bounds {
            let complete: Option<Vec<Vec<NodeIndex>>> = node_types
                .iter()
                .map(|node_type| graph.lookup_range(node_type, property, lower, upper))
                .collect();
            if let Some(matching) = complete {
                let indexed_set: HashSet<_> = matching.into_iter().flatten().collect();
                let original_set: HashSet<_> = nodes.iter().copied().collect();
                let candidates: Vec<_> = indexed_set.intersection(&original_set).copied().collect();

                let remaining_conditions: HashMap<_, _> = conditions
                    .iter()
                    .filter(|(k, _)| *k != property)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();

                if remaining_conditions.is_empty() {
                    return candidates;
                } else {
                    return filter_nodes_by_conditions(graph, candidates, &remaining_conditions);
                }
            }
        }
    }

    let regex_cache = precompile_regex_patterns(conditions);

    scan_by_conditions(graph, nodes, conditions, &regex_cache)
}

/// Keep the nodes whose every field satisfies its condition, reading each
/// field once per node: nothing is read twice, so there is nothing to cache,
/// and alias resolution depends on the node's type alone, so it is redone only
/// when the type changes.
fn scan_by_conditions(
    graph: &DirGraph,
    nodes: Vec<NodeIndex>,
    conditions: &HashMap<String, FilterCondition>,
    regex_cache: &HashMap<String, regex::Regex>,
) -> Vec<NodeIndex> {
    let keys: Vec<(&str, &FilterCondition)> = conditions
        .iter()
        .map(|(key, condition)| (key.as_str(), condition))
        .collect();
    let mut resolved_for: Option<&str> = None;
    let mut resolved: Vec<&str> = Vec::with_capacity(keys.len());

    nodes
        .into_iter()
        .filter(|&idx| {
            let Some(node) = graph.node_view(idx) else {
                return false;
            };
            let node_type = node.node_type_str(&graph.interner);
            if resolved_for != Some(node_type) {
                resolved.clear();
                resolved.extend(
                    keys.iter()
                        .map(|(key, _)| graph.resolve_alias(node_type, key)),
                );
                resolved_for = Some(node_type);
            }
            keys.iter().zip(&resolved).all(|((_, condition), field)| {
                match node.get_field_ref(field) {
                    Some(v) => matches_condition_cached(&v, condition, regex_cache),
                    // Missing field is treated as null
                    None => matches_missing_field(condition),
                }
            })
        })
        .collect()
}

/// Multi-field ordering over precomputed per-node sort keys (positional,
/// aligned with `sort_fields`). No per-comparison hashing — the keys are
/// materialized once into a `Vec`, so the sort is plain slice comparisons.
///
/// Ranked by [`total_order`], with a missing field standing in as NULL, so the
/// comparison is total: `sort_by` and `select_nth_unstable_by` both abort the
/// process on a comparator that is not. The earlier form skipped both cases —
/// a missing field and a cross-type pair — which was intransitive, and it
/// `return`ed on the first *comparable* field even when that field tied, so
/// the second and later sort fields never broke a tie.
#[inline]
fn cmp_sort_keys(
    a: &[Option<Value>],
    b: &[Option<Value>],
    sort_fields: &[(String, bool)],
) -> std::cmp::Ordering {
    for (i, (_, ascending)) in sort_fields.iter().enumerate() {
        let va = a[i].as_ref().unwrap_or(&Value::Null);
        let vb = b[i].as_ref().unwrap_or(&Value::Null);
        let ordering = total_order(va, vb);
        let oriented = if *ascending {
            ordering
        } else {
            ordering.reverse()
        };
        if oriented != std::cmp::Ordering::Equal {
            return oriented;
        }
    }
    std::cmp::Ordering::Equal
}

/// Materialize (sort-key, node) pairs once. Each node's sort-field values are
/// fetched in `sort_fields` order; a missing field is `None` and sorts as NULL
/// (last ascending, first descending — the Cypher default placement).
fn build_sort_keys(
    graph: &DirGraph,
    nodes: &[NodeIndex],
    sort_fields: &[(String, bool)],
) -> Vec<(Vec<Option<Value>>, NodeIndex)> {
    nodes
        .iter()
        .map(|&idx| {
            let node = graph.node_view(idx);
            let keys = sort_fields
                .iter()
                .map(|(field, _)| {
                    node.as_ref()
                        .and_then(|n| n.get_field_ref(field).map(Cow::into_owned))
                })
                .collect();
            (keys, idx)
        })
        .collect()
}

fn sort_nodes_by_fields(
    graph: &DirGraph,
    nodes: Vec<NodeIndex>,
    sort_fields: &[(String, bool)],
) -> Vec<NodeIndex> {
    let mut keyed = build_sort_keys(graph, &nodes, sort_fields);
    keyed.sort_by(|(a, _), (b, _)| cmp_sort_keys(a, b, sort_fields));
    keyed.into_iter().map(|(_, idx)| idx).collect()
}

/// Return the `k` smallest-by-`sort_fields` nodes, in order. O(N) partition +
/// O(k log k) sort instead of a full O(N log N) sort — for `ORDER BY … LIMIT k`
/// with `k << N` (the fluent `select(sort=…, limit=k)` shape).
fn top_k_nodes_by_fields(
    graph: &DirGraph,
    nodes: Vec<NodeIndex>,
    sort_fields: &[(String, bool)],
    k: usize,
) -> Vec<NodeIndex> {
    if k >= nodes.len() {
        return sort_nodes_by_fields(graph, nodes, sort_fields);
    }
    let mut keyed = build_sort_keys(graph, &nodes, sort_fields);
    keyed.select_nth_unstable_by(k - 1, |(a, _), (b, _)| cmp_sort_keys(a, b, sort_fields));
    keyed.truncate(k);
    keyed.sort_by(|(a, _), (b, _)| cmp_sort_keys(a, b, sort_fields));
    keyed.into_iter().map(|(_, idx)| idx).collect()
}

pub fn process_nodes(
    graph: &DirGraph,
    nodes: Vec<NodeIndex>,
    conditions: Option<&HashMap<String, FilterCondition>>,
    sort_fields: Option<&Vec<(String, bool)>>,
    max_nodes: Option<usize>,
) -> Vec<NodeIndex> {
    let mut result = if let Some(max) = max_nodes {
        Vec::with_capacity(max.min(nodes.len()))
    } else {
        Vec::with_capacity(nodes.len())
    };

    result.extend(nodes);

    if let Some(conditions) = conditions {
        result = filter_nodes_by_conditions(graph, result, conditions);
    }

    match (sort_fields, max_nodes) {
        (Some(fields), Some(max)) if max < result.len() => {
            result = top_k_nodes_by_fields(graph, result, fields, max);
        }
        (Some(fields), _) => {
            result = sort_nodes_by_fields(graph, result, fields);
            if let Some(max) = max_nodes {
                result.truncate(max);
            }
        }
        (None, Some(max)) => result.truncate(max),
        (None, None) => {}
    }

    result
}

/// Seed a fresh selection level with every node carrying `label` as its
/// primary type OR a secondary label (`DirGraph::nodes_with_label`) — the
/// label-aware counterpart to the `type`-equals fast path in `filter_nodes`.
/// Backs the fluent `select(..., include_secondary=True)` entry point.
///
/// On a single-label graph this selects exactly the same nodes as the
/// primary `type == label` filter.
pub fn filter_nodes_by_label(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    label: &str,
    sort_fields: Option<Vec<(String, bool)>>,
    max_nodes: Option<usize>,
) -> Result<(), String> {
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    let candidates = graph.nodes_with_label(label);
    let processed = process_nodes(graph, candidates, None, sort_fields.as_ref(), max_nodes);
    if !processed.is_empty() {
        level.add_selection(None, processed);
    }
    level.operations.push(SelectionOperation::Custom(format!(
        "select(:{label}, include_secondary=True)"
    )));
    Ok(())
}

/// The fluent `select(node_type)`: seed the current level with the nodes of
/// `node_type` — by primary type, or every node carrying it as a label when
/// `include_secondary` — keep those `valid_time` admits, then sort and keep
/// the first `max_nodes` per group. The filter runs before the sort and the
/// limit, so a limit counts visible nodes. An empty filter takes the seeding
/// path unchanged.
pub fn select_nodes(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    node_type: &str,
    include_secondary: bool,
    sort_fields: Option<Vec<(String, bool)>>,
    max_nodes: Option<usize>,
    valid_time: &FluentFilter,
) -> Result<(), String> {
    let filtered = !valid_time.is_empty();
    let (seed_sort, seed_limit) = if filtered {
        (None, None)
    } else {
        (sort_fields.clone(), max_nodes)
    };
    if include_secondary {
        filter_nodes_by_label(graph, selection, node_type, seed_sort, seed_limit)?;
    } else {
        let conditions = HashMap::from([(
            TYPE_FIELD.to_string(),
            FilterCondition::Equals(Value::String(node_type.to_string())),
        )]);
        filter_nodes(graph, selection, conditions, seed_sort, seed_limit)?;
    }
    if !filtered {
        return Ok(());
    }
    valid_time.retain_level(graph, selection)?;
    sort_and_limit_level(graph, selection, sort_fields.as_ref(), max_nodes);
    Ok(())
}

/// Sort each group of `selection`'s current level and keep its first
/// `max_nodes` — what a seeding step does after a filter it had to run
/// before its limit.
pub(crate) fn sort_and_limit_level(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    sort_fields: Option<&Vec<(String, bool)>>,
    max_nodes: Option<usize>,
) {
    if sort_fields.is_none() && max_nodes.is_none() {
        return;
    }
    let current_index = selection.get_level_count().saturating_sub(1);
    if let Some(level) = selection.get_level_mut(current_index) {
        for children in level.selections.values_mut() {
            let nodes = std::mem::take(children);
            *children = process_nodes(graph, nodes, None, sort_fields, max_nodes);
        }
    }
}

pub fn filter_nodes(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    conditions: HashMap<String, FilterCondition>,
    sort_fields: Option<Vec<(String, bool)>>,
    max_nodes: Option<usize>,
) -> Result<(), String> {
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    // Selections are deliberately not cleared here: each filter builds on the
    // previous selection, which is what makes filters chainable.

    if level.selections.is_empty() {
        if conditions.len() == 1 {
            if let Some((key, FilterCondition::Equals(Value::String(type_value)))) =
                conditions.iter().next()
            {
                if key == TYPE_FIELD {
                    if let Some(type_nodes) = graph.type_indices.get(type_value) {
                        let processed = process_nodes(
                            graph,
                            type_nodes.to_vec(),
                            None,
                            sort_fields.as_ref(),
                            max_nodes,
                        );

                        if !processed.is_empty() {
                            level.add_selection(None, processed);
                        }
                    }
                    // Always record the filter operation (even if 0 nodes matched)
                    level
                        .operations
                        .push(SelectionOperation::Filter(conditions));
                    return Ok(());
                }
            }
        }

        let g = &graph.graph;
        let estimated_capacity = g.node_count() / 2;
        let mut all_nodes = Vec::with_capacity(estimated_capacity);
        all_nodes.extend(g.node_indices());

        let processed = process_nodes(
            graph,
            all_nodes,
            Some(&conditions),
            sort_fields.as_ref(),
            max_nodes,
        );

        if !processed.is_empty() {
            level.add_selection(None, processed);
        }
    } else {
        let mut new_selections = HashMap::new();

        for (parent, children) in level.selections.iter() {
            let processed = process_nodes(
                graph,
                children.clone(),
                Some(&conditions),
                sort_fields.as_ref(),
                max_nodes,
            );

            if !processed.is_empty() {
                new_selections.insert(*parent, processed);
            }
        }

        level.selections = new_selections;
    }

    level
        .operations
        .push(SelectionOperation::Filter(conditions));
    if let Some(fields) = sort_fields {
        level.operations.push(SelectionOperation::Sort(fields));
    }

    Ok(())
}

pub fn sort_nodes(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    sort_fields: Vec<(String, bool)>,
) -> Result<(), String> {
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    if level.selections.is_empty() {
        let g = &graph.graph;
        let mut all_nodes = Vec::with_capacity(g.node_count() / 2);
        all_nodes.extend(g.node_indices());

        let sorted = sort_nodes_by_fields(graph, all_nodes, &sort_fields);
        if !sorted.is_empty() {
            level.add_selection(None, sorted);
        }
    } else {
        let mut new_selections = HashMap::new();

        for (parent, children) in level.selections.iter() {
            let sorted = sort_nodes_by_fields(graph, children.clone(), &sort_fields);
            if !sorted.is_empty() {
                new_selections.insert(*parent, sorted);
            }
        }

        level.selections = new_selections;
    }

    level.operations.push(SelectionOperation::Sort(sort_fields));
    Ok(())
}

pub fn limit_nodes_per_group(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    max_per_group: usize,
) -> Result<(), String> {
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    if level.selections.is_empty() {
        let g = &graph.graph;
        let mut all_nodes = Vec::with_capacity(g.node_count().min(max_per_group));
        all_nodes.extend(g.node_indices().take(max_per_group));

        if !all_nodes.is_empty() {
            level.add_selection(None, all_nodes);
        }
    } else {
        let mut new_selections = HashMap::new();

        for (parent, children) in level.selections.iter() {
            let mut limited = children.clone();
            limited.truncate(max_per_group);
            if !limited.is_empty() {
                new_selections.insert(*parent, limited);
            }
        }

        level.selections = new_selections;
    }

    Ok(())
}

/// Keep nodes matching at least one of the condition sets (OR logic).
pub fn filter_nodes_any(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    condition_sets: &[HashMap<String, FilterCondition>],
    sort_fields: Option<Vec<(String, bool)>>,
    max_nodes: Option<usize>,
) -> Result<(), String> {
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    let mut regex_cache = HashMap::new();
    for conditions in condition_sets {
        for condition in conditions.values() {
            collect_regex_patterns(condition, &mut regex_cache);
        }
    }

    let matches_any = |idx: NodeIndex| -> bool {
        if let Some(node) = graph.node_view(idx) {
            condition_sets.iter().any(|conditions| {
                conditions.iter().all(|(key, condition)| {
                    let resolved = graph.resolve_alias(node.node_type_str(&graph.interner), key);
                    match node.get_field_ref(resolved) {
                        Some(v) => matches_condition_cached(&v, condition, &regex_cache),
                        None => matches_missing_field(condition),
                    }
                })
            })
        } else {
            false
        }
    };

    if level.selections.is_empty() {
        let nodes: Vec<NodeIndex> = graph
            .graph
            .node_indices()
            .filter(|&idx| matches_any(idx))
            .collect();
        let processed = process_nodes(graph, nodes, None, sort_fields.as_ref(), max_nodes);
        if !processed.is_empty() {
            level.add_selection(None, processed);
        }
    } else {
        let mut new_selections = HashMap::new();
        for (parent, children) in level.selections.iter() {
            let filtered: Vec<NodeIndex> = children
                .iter()
                .copied()
                .filter(|&idx| matches_any(idx))
                .collect();
            let processed = process_nodes(graph, filtered, None, sort_fields.as_ref(), max_nodes);
            if !processed.is_empty() {
                new_selections.insert(*parent, processed);
            }
        }
        level.selections = new_selections;
    }

    level
        .operations
        .push(SelectionOperation::Custom("filter_any".to_string()));
    if let Some(fields) = sort_fields {
        level.operations.push(SelectionOperation::Sort(fields));
    }
    Ok(())
}

pub fn offset_nodes(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    n: usize,
) -> Result<(), String> {
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    if level.selections.is_empty() {
        let g = &graph.graph;
        let all_nodes: Vec<NodeIndex> = g.node_indices().skip(n).collect();
        if !all_nodes.is_empty() {
            level.add_selection(None, all_nodes);
        }
    } else {
        let mut new_selections = HashMap::new();
        for (parent, children) in level.selections.iter() {
            if children.len() > n {
                let skipped = children[n..].to_vec();
                new_selections.insert(*parent, skipped);
            }
            // If n >= children.len(), drop this group entirely
        }
        level.selections = new_selections;
    }

    Ok(())
}

/// Filter selection to nodes that have at least one connection of the given
/// type — under `valid_time`, one that is visible and reaches a visible node.
pub fn filter_by_connection(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    connection_type: &str,
    direction: Option<petgraph::Direction>,
    valid_time: Option<&FluentFilter>,
) -> Result<(), String> {
    let valid_time = valid_time.filter(|filter| !filter.is_empty());
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    let conn_key = InternedKey::from_str(connection_type);
    // Fast path: if the backend exposes a bulk source list for this
    // conn type (disk's persisted `conn_type_index_*`, mapped's lazy
    // `MappedTypeIndex` built on first hit), hoist it into a HashSet
    // before the per-node loop so `has_conn` is O(1) per node instead
    // of one `edges_directed_filtered` iterator per node. Avoids
    // 80k+ per-call lock + alloc on mapped `where_connected` shapes.
    // Outgoing-only today — the disk index is outgoing-keyed; the
    // incoming side still falls back to the per-node scan.
    // The source list says nothing about validity, so a filter walks.
    let out_sources: Option<HashSet<u32>> = match valid_time {
        Some(_) => None,
        None => graph
            .graph
            .sources_for_conn_type_bounded(conn_key, None)
            .map(|v| v.into_iter().collect()),
    };
    let visible = |e: &GraphEdgeRef<'_>, far: NodeIndex| {
        e.connection_type() == conn_key
            && valid_time.is_none_or(|filter| {
                filter
                    .admits_hop(graph, e.id(), conn_key, e.source(), far)
                    .unwrap_or(false)
            })
    };
    let has_conn = |idx: NodeIndex| -> bool {
        let outgoing = || {
            graph
                .graph
                .edges_directed_filtered(idx, petgraph::Direction::Outgoing, Some(conn_key))
                .any(|e| visible(&e, e.target()))
        };
        let incoming = || {
            graph
                .graph
                .edges_directed_filtered(idx, petgraph::Direction::Incoming, Some(conn_key))
                .any(|e| visible(&e, e.source()))
        };
        let outgoing_hit = || match &out_sources {
            Some(set) => set.contains(&(idx.index() as u32)),
            None => outgoing(),
        };
        match direction {
            Some(petgraph::Direction::Outgoing) => outgoing_hit(),
            Some(petgraph::Direction::Incoming) => incoming(),
            None => outgoing_hit() || incoming(),
        }
    };

    if level.selections.is_empty() {
        let nodes: Vec<NodeIndex> = graph
            .graph
            .node_indices()
            .filter(|&idx| has_conn(idx))
            .collect();
        if !nodes.is_empty() {
            level.add_selection(None, nodes);
        }
    } else {
        let mut new_selections = HashMap::new();
        for (parent, children) in level.selections.iter() {
            let filtered: Vec<NodeIndex> = children
                .iter()
                .copied()
                .filter(|&idx| has_conn(idx))
                .collect();
            if !filtered.is_empty() {
                new_selections.insert(*parent, filtered);
            }
        }
        level.selections = new_selections;
    }

    level.operations.push(SelectionOperation::Custom(format!(
        "has_connection({})",
        connection_type
    )));
    valid_time.map_or(Ok(()), FluentFilter::finish)
}

/// Keep the nodes with no relationship (`include_orphans`) or with some —
/// under `valid_time`, counting only the relationships it admits to nodes it
/// admits, and seeding an empty selection with visible nodes only.
pub fn filter_orphan_nodes(
    graph: &DirGraph,
    selection: &mut CurrentSelection,
    include_orphans: bool,
    sort_fields: Option<&Vec<(String, bool)>>,
    max_nodes: Option<usize>,
    valid_time: Option<&FluentFilter>,
) -> Result<(), String> {
    let valid_time = valid_time.filter(|filter| !filter.is_empty());
    let current_index = selection.get_level_count().saturating_sub(1);
    let level = selection
        .get_level_mut(current_index)
        .ok_or_else(|| "No active selection level".to_string())?;

    let is_orphan = |node_idx: NodeIndex| match valid_time {
        Some(filter) => filter.visible_degree(graph, node_idx) == 0,
        None => {
            graph
                .graph
                .neighbors_directed(node_idx, petgraph::Direction::Outgoing)
                .count()
                == 0
                && graph
                    .graph
                    .neighbors_directed(node_idx, petgraph::Direction::Incoming)
                    .count()
                    == 0
        }
    };

    if level.selections.is_empty() {
        let nodes = graph
            .graph
            .node_indices()
            .filter(|&idx| valid_time.is_none_or(|filter| filter.admits_node(graph, idx)))
            .filter(|&idx| include_orphans == is_orphan(idx))
            .collect::<Vec<_>>();

        let processed = process_nodes(graph, nodes, None, sort_fields, max_nodes);

        if !processed.is_empty() {
            level.add_selection(None, processed);
        }
    } else {
        let mut new_selections = HashMap::new();

        for (parent, children) in level.selections.iter() {
            let filtered = children
                .iter()
                .filter(|&&idx| include_orphans == is_orphan(idx))
                .copied()
                .collect::<Vec<_>>();

            let processed = process_nodes(graph, filtered, None, sort_fields, max_nodes);

            if !processed.is_empty() {
                new_selections.insert(*parent, processed);
            }
        }

        level.selections = new_selections;
    }

    level.operations.push(SelectionOperation::Custom(format!(
        "filter_orphans(include={})",
        include_orphans
    )));
    if let Some(fields) = sort_fields {
        level
            .operations
            .push(SelectionOperation::Sort(fields.clone()));
    }

    valid_time.map_or(Ok(()), FluentFilter::finish)
}

// Test data uses the literal `3.14` as a plain float, not an approximation of PI.
#[cfg(test)]
#[allow(clippy::approx_constant)]
mod tests {
    use super::*;
    use crate::datatypes::values::{FilterCondition, Value};
    use chrono::NaiveDate;

    // ── values_equal: cross-type numeric comparisons ──

    #[test]
    fn test_values_equal_same_type() {
        assert!(values_equal(&Value::Int64(5), &Value::Int64(5)));
        assert!(values_equal(&Value::Float64(3.14), &Value::Float64(3.14)));
        assert!(values_equal(
            &Value::String("abc".into()),
            &Value::String("abc".into())
        ));
        // Cypher three-valued logic: NULL ≠ NULL (returns NULL, treated as false)
        assert!(!values_equal(&Value::Null, &Value::Null));
        assert!(!values_equal(&Value::Null, &Value::Int64(5)));
        assert!(!values_equal(&Value::Int64(5), &Value::Null));
    }

    #[test]
    fn test_values_equal_int_float_crosstype() {
        assert!(values_equal(&Value::Int64(5), &Value::Float64(5.0)));
        assert!(values_equal(&Value::Float64(5.0), &Value::Int64(5)));
        assert!(!values_equal(&Value::Int64(5), &Value::Float64(5.1)));
    }

    #[test]
    fn test_values_equal_uniqueid_int() {
        assert!(values_equal(&Value::UniqueId(10), &Value::Int64(10)));
        assert!(values_equal(&Value::Int64(10), &Value::UniqueId(10)));
        assert!(!values_equal(&Value::UniqueId(10), &Value::Int64(11)));
    }

    #[test]
    fn test_values_equal_uniqueid_float() {
        assert!(values_equal(&Value::UniqueId(7), &Value::Float64(7.0)));
        assert!(!values_equal(&Value::UniqueId(7), &Value::Float64(7.5)));
    }

    #[test]
    fn test_values_equal_different_types() {
        assert!(!values_equal(&Value::Int64(1), &Value::String("1".into())));
        assert!(!values_equal(&Value::Boolean(true), &Value::Int64(1)));
    }

    // ── compare_values: ordering ──

    #[test]
    fn test_compare_values_integers() {
        assert_eq!(
            compare_values(&Value::Int64(1), &Value::Int64(2)),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_values(&Value::Int64(2), &Value::Int64(2)),
            Some(std::cmp::Ordering::Equal)
        );
        assert_eq!(
            compare_values(&Value::Int64(3), &Value::Int64(2)),
            Some(std::cmp::Ordering::Greater)
        );
    }

    #[test]
    fn test_compare_values_floats() {
        assert_eq!(
            compare_values(&Value::Float64(1.0), &Value::Float64(2.0)),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_values(&Value::Float64(2.0), &Value::Float64(2.0)),
            Some(std::cmp::Ordering::Equal)
        );
    }

    #[test]
    fn test_compare_values_cross_type_numeric() {
        assert_eq!(
            compare_values(&Value::Int64(1), &Value::Float64(2.5)),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_values(&Value::Float64(3.0), &Value::Int64(2)),
            Some(std::cmp::Ordering::Greater)
        );
    }

    #[test]
    fn test_compare_values_cross_type_numeric_is_exact_past_f64_integer_precision() {
        let boundary = 1i64 << 53;
        for (integer, float, expected) in [
            (boundary, boundary as f64, std::cmp::Ordering::Equal),
            (boundary + 1, boundary as f64, std::cmp::Ordering::Greater),
            (-boundary, -(boundary as f64), std::cmp::Ordering::Equal),
            (-boundary - 1, -(boundary as f64), std::cmp::Ordering::Less),
        ] {
            assert_eq!(
                compare_values(&Value::Int64(integer), &Value::Float64(float)),
                Some(expected)
            );
            assert_eq!(
                compare_values(&Value::Float64(float), &Value::Int64(integer)),
                Some(expected.reverse())
            );
        }
        assert_eq!(
            compare_values(&Value::Int64(0), &Value::Float64(f64::NAN)),
            None
        );
    }

    #[test]
    fn test_compare_values_strings() {
        assert_eq!(
            compare_values(&Value::String("abc".into()), &Value::String("def".into())),
            Some(std::cmp::Ordering::Less)
        );
    }

    #[test]
    fn test_compare_values_null_ordering() {
        assert_eq!(
            compare_values(&Value::Null, &Value::Int64(0)),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_values(&Value::Int64(0), &Value::Null),
            Some(std::cmp::Ordering::Greater)
        );
        assert_eq!(
            compare_values(&Value::Null, &Value::Null),
            Some(std::cmp::Ordering::Equal)
        );
    }

    #[test]
    fn test_compare_values_incompatible_types() {
        assert_eq!(
            compare_values(&Value::String("a".into()), &Value::Int64(1)),
            None
        );
        assert_eq!(
            compare_values(&Value::Boolean(true), &Value::Float64(1.0)),
            None
        );
    }

    #[test]
    fn test_compare_values_datetime_vs_string() {
        let date = NaiveDate::from_ymd_opt(2024, 6, 15).unwrap();
        let result = compare_values(&Value::DateTime(date), &Value::String("2024-06-15".into()));
        assert_eq!(result, Some(std::cmp::Ordering::Equal));

        let result = compare_values(&Value::DateTime(date), &Value::String("2024-01-01".into()));
        assert_eq!(result, Some(std::cmp::Ordering::Greater));
    }

    /// A date is midnight on that date for `=` exactly as it already is for
    /// `<`/`>` (CYPHER.md's ordering rule). `scalar_values_equal` used to fall
    /// through to `_ => false`, so `=` and `<>` contradicted `<=`/`>=` on the
    /// same pair, and `IN`, the pattern matchers and `RelEdgePredicate::Eq`
    /// inherited the contradiction.
    #[test]
    fn a_date_equals_midnight_on_that_date() {
        let date = NaiveDate::from_ymd_opt(2024, 3, 15).unwrap();
        let midnight = Value::Timestamp(date.and_hms_opt(0, 0, 0).unwrap());
        let noon = Value::Timestamp(date.and_hms_opt(12, 0, 0).unwrap());
        let day = Value::DateTime(date);

        assert!(values_equal(&day, &midnight));
        assert!(values_equal(&midnight, &day));
        assert_eq!(predicate_values_equal(&day, &midnight), Some(true));
        assert_eq!(predicate_values_equal(&midnight, &day), Some(true));

        assert!(!values_equal(&day, &noon));
        assert_eq!(predicate_values_equal(&day, &noon), Some(false));
        assert_eq!(predicate_values_equal(&noon, &day), Some(false));

        // A different date is never midnight on this one.
        let other = Value::DateTime(NaiveDate::from_ymd_opt(2024, 3, 16).unwrap());
        assert_eq!(predicate_values_equal(&other, &midnight), Some(false));

        // A string is compared by parsing it, for `=` as for `<`
        // (`test_compare_values_datetime_vs_string`); text that does not parse
        // is another type family, so `=` is false.
        let text = Value::String("2024-03-15".into());
        assert_eq!(predicate_values_equal(&day, &text), Some(true));
        assert_eq!(predicate_values_equal(&midnight, &text), Some(true));
        assert_eq!(predicate_values_equal(&noon, &text), Some(false));
        let garbage = Value::String("garbage".into());
        assert_eq!(predicate_values_equal(&day, &garbage), Some(false));
        assert!(!values_equal(&day, &garbage));
    }

    /// The property that would have caught the class: for any two temporal
    /// values, exactly one of `<`, `=`, `>` holds. `compare_values` and
    /// `predicate_values_equal` must never disagree about `Equal`.
    #[test]
    fn temporal_equality_and_ordering_agree_on_trichotomy() {
        let mut values = Vec::new();
        for day in [14u32, 15, 16] {
            let date = NaiveDate::from_ymd_opt(2024, 3, day).unwrap();
            values.push(Value::DateTime(date));
            for (h, m) in [(0, 0), (0, 1), (12, 0), (23, 59)] {
                values.push(Value::Timestamp(date.and_hms_opt(h, m, 0).unwrap()));
            }
        }
        for a in &values {
            for b in &values {
                let ordering = compare_values(a, b).unwrap_or_else(|| {
                    panic!("temporal pair has no ordering: {a:?} vs {b:?}");
                });
                let equal = predicate_values_equal(a, b);
                assert_eq!(
                    equal,
                    Some(ordering.is_eq()),
                    "trichotomy broken for {a:?} vs {b:?}: ordering {ordering:?}, equality {equal:?}"
                );
            }
        }
    }

    /// `total_order` is a separate function with a separate contract
    /// (`ORDER BY`, `min`, `max`), and the equality fix must not move it: a
    /// date and midnight already share a rank *and* compare Equal there.
    #[test]
    fn total_order_is_unchanged_by_temporal_equality() {
        let date = NaiveDate::from_ymd_opt(2024, 3, 15).unwrap();
        let day = Value::DateTime(date);
        let midnight = Value::Timestamp(date.and_hms_opt(0, 0, 0).unwrap());
        let noon = Value::Timestamp(date.and_hms_opt(12, 0, 0).unwrap());
        assert_eq!(total_order(&day, &midnight), std::cmp::Ordering::Equal);
        assert_eq!(total_order(&day, &noon), std::cmp::Ordering::Less);
        assert_eq!(total_order(&noon, &day), std::cmp::Ordering::Greater);
        // DISTINCT / grouping keys stay structural: the two are still two.
        assert_ne!(day, midnight);
    }

    // ── matches_condition: filter operators ──

    #[test]
    fn test_matches_condition_equals() {
        assert!(matches_condition(
            &Value::Int64(5),
            &FilterCondition::Equals(Value::Int64(5))
        ));
        assert!(!matches_condition(
            &Value::Int64(5),
            &FilterCondition::Equals(Value::Int64(6))
        ));
    }

    #[test]
    fn test_matches_condition_not_equals() {
        assert!(matches_condition(
            &Value::Int64(5),
            &FilterCondition::NotEquals(Value::Int64(6))
        ));
        assert!(!matches_condition(
            &Value::Int64(5),
            &FilterCondition::NotEquals(Value::Int64(5))
        ));
    }

    #[test]
    fn test_matches_condition_greater_than() {
        assert!(matches_condition(
            &Value::Int64(10),
            &FilterCondition::GreaterThan(Value::Int64(5))
        ));
        assert!(!matches_condition(
            &Value::Int64(5),
            &FilterCondition::GreaterThan(Value::Int64(5))
        ));
        assert!(!matches_condition(
            &Value::Int64(3),
            &FilterCondition::GreaterThan(Value::Int64(5))
        ));
    }

    #[test]
    fn test_matches_condition_greater_than_equals() {
        assert!(matches_condition(
            &Value::Int64(10),
            &FilterCondition::GreaterThanEquals(Value::Int64(5))
        ));
        assert!(matches_condition(
            &Value::Int64(5),
            &FilterCondition::GreaterThanEquals(Value::Int64(5))
        ));
        assert!(!matches_condition(
            &Value::Int64(3),
            &FilterCondition::GreaterThanEquals(Value::Int64(5))
        ));
    }

    #[test]
    fn test_matches_condition_less_than() {
        assert!(matches_condition(
            &Value::Int64(3),
            &FilterCondition::LessThan(Value::Int64(5))
        ));
        assert!(!matches_condition(
            &Value::Int64(5),
            &FilterCondition::LessThan(Value::Int64(5))
        ));
    }

    #[test]
    fn test_matches_condition_less_than_equals() {
        assert!(matches_condition(
            &Value::Int64(3),
            &FilterCondition::LessThanEquals(Value::Int64(5))
        ));
        assert!(matches_condition(
            &Value::Int64(5),
            &FilterCondition::LessThanEquals(Value::Int64(5))
        ));
        assert!(!matches_condition(
            &Value::Int64(6),
            &FilterCondition::LessThanEquals(Value::Int64(5))
        ));
    }

    #[test]
    fn test_matches_condition_in() {
        let targets = vec![Value::Int64(1), Value::Int64(2), Value::Int64(3)];
        assert!(matches_condition(
            &Value::Int64(2),
            &FilterCondition::In(targets.clone())
        ));
        assert!(!matches_condition(
            &Value::Int64(5),
            &FilterCondition::In(targets)
        ));
    }

    #[test]
    fn test_matches_condition_between() {
        assert!(matches_condition(
            &Value::Int64(5),
            &FilterCondition::Between(Value::Int64(1), Value::Int64(10))
        ));
        assert!(matches_condition(
            &Value::Int64(1),
            &FilterCondition::Between(Value::Int64(1), Value::Int64(10))
        ));
        assert!(matches_condition(
            &Value::Int64(10),
            &FilterCondition::Between(Value::Int64(1), Value::Int64(10))
        ));
        assert!(!matches_condition(
            &Value::Int64(0),
            &FilterCondition::Between(Value::Int64(1), Value::Int64(10))
        ));
        assert!(!matches_condition(
            &Value::Int64(11),
            &FilterCondition::Between(Value::Int64(1), Value::Int64(10))
        ));
    }

    #[test]
    fn test_matches_condition_is_null() {
        assert!(matches_condition(&Value::Null, &FilterCondition::IsNull));
        assert!(!matches_condition(
            &Value::Int64(0),
            &FilterCondition::IsNull
        ));
    }

    #[test]
    fn test_matches_condition_is_not_null() {
        assert!(matches_condition(
            &Value::Int64(0),
            &FilterCondition::IsNotNull
        ));
        assert!(!matches_condition(
            &Value::Null,
            &FilterCondition::IsNotNull
        ));
    }

    // ── matches_condition: string predicates ──

    #[test]
    fn test_matches_condition_contains() {
        assert!(matches_condition(
            &Value::String("hello world".into()),
            &FilterCondition::Contains(Value::String("world".into()))
        ));
        assert!(matches_condition(
            &Value::String("hello world".into()),
            &FilterCondition::Contains(Value::String("hello".into()))
        ));
        assert!(!matches_condition(
            &Value::String("hello".into()),
            &FilterCondition::Contains(Value::String("world".into()))
        ));
        assert!(!matches_condition(
            &Value::Int64(42),
            &FilterCondition::Contains(Value::String("4".into()))
        ));
    }

    #[test]
    fn test_matches_condition_starts_with() {
        assert!(matches_condition(
            &Value::String("hello world".into()),
            &FilterCondition::StartsWith(Value::String("hello".into()))
        ));
        assert!(!matches_condition(
            &Value::String("hello world".into()),
            &FilterCondition::StartsWith(Value::String("world".into()))
        ));
        assert!(!matches_condition(
            &Value::Int64(42),
            &FilterCondition::StartsWith(Value::String("4".into()))
        ));
    }

    #[test]
    fn test_matches_condition_ends_with() {
        assert!(matches_condition(
            &Value::String("hello world".into()),
            &FilterCondition::EndsWith(Value::String("world".into()))
        ));
        assert!(!matches_condition(
            &Value::String("hello world".into()),
            &FilterCondition::EndsWith(Value::String("hello".into()))
        ));
        assert!(!matches_condition(
            &Value::Int64(42),
            &FilterCondition::EndsWith(Value::String("2".into()))
        ));
    }

    #[test]
    fn test_matches_condition_all_is_a_conjunction() {
        let range = FilterCondition::All(vec![
            FilterCondition::GreaterThanEquals(Value::Int64(30)),
            FilterCondition::LessThanEquals(Value::Int64(35)),
        ]);
        assert!(matches_condition(&Value::Int64(30), &range));
        assert!(matches_condition(&Value::Int64(35), &range));
        assert!(!matches_condition(&Value::Int64(29), &range));
        assert!(!matches_condition(&Value::Int64(36), &range));
    }

    #[test]
    fn test_matches_condition_all_nests() {
        let condition = FilterCondition::All(vec![
            FilterCondition::StartsWith(Value::String("Person_1".into())),
            FilterCondition::Not(Box::new(FilterCondition::EndsWith(Value::String(
                "0".into(),
            )))),
        ]);
        assert!(matches_condition(
            &Value::String("Person_11".into()),
            &condition
        ));
        assert!(!matches_condition(
            &Value::String("Person_10".into()),
            &condition
        ));
        assert!(!matches_condition(
            &Value::String("Person_20".into()),
            &condition
        ));
    }

    #[test]
    fn test_missing_field_only_satisfies_is_null() {
        assert!(matches_missing_field(&FilterCondition::IsNull));
        assert!(!matches_missing_field(&FilterCondition::IsNotNull));
        // A conjunction is only satisfied by a missing field when every arm is.
        assert!(matches_missing_field(&FilterCondition::All(vec![
            FilterCondition::IsNull,
            FilterCondition::IsNull,
        ])));
        assert!(!matches_missing_field(&FilterCondition::All(vec![
            FilterCondition::IsNull,
            FilterCondition::GreaterThan(Value::Int64(1)),
        ])));
    }

    // ── parse_date_string ──

    #[test]
    fn test_parse_date_string_iso() {
        let result = parse_date_string("2024-06-15");
        assert_eq!(result, Some(NaiveDate::from_ymd_opt(2024, 6, 15).unwrap()));
    }

    #[test]
    fn test_parse_date_string_slash() {
        let result = parse_date_string("2024/06/15");
        assert_eq!(result, Some(NaiveDate::from_ymd_opt(2024, 6, 15).unwrap()));
    }

    #[test]
    fn test_parse_date_string_invalid() {
        assert_eq!(parse_date_string("not-a-date"), None);
        assert_eq!(parse_date_string(""), None);
        // Eight digits that are no calendar day, or padded ones, are not dates.
        assert_eq!(parse_date_string("20090230"), None);
        assert_eq!(parse_date_string(" 20090201"), None);
        assert_eq!(parse_date_string("2009020"), None);
    }

    #[test]
    fn test_parse_date_string_basic_iso() {
        assert_eq!(
            parse_date_string("19910201"),
            NaiveDate::from_ymd_opt(1991, 2, 1)
        );
        assert!(may_parse_as_temporal("19910201"));
        assert!(parses_as_temporal("19910201"));
        assert!(!may_parse_as_temporal("1991020"));
        let date = Value::DateTime(NaiveDate::from_ymd_opt(1991, 2, 1).unwrap());
        let text = Value::String("19910201".into());
        assert_eq!(
            compare_values(&date, &text),
            Some(std::cmp::Ordering::Equal)
        );
        assert!(values_equal(&date, &text));
        assert_eq!(
            compare_values(&date, &Value::String("19900101".into())),
            Some(std::cmp::Ordering::Greater)
        );
    }
}

#[cfg(test)]
#[path = "predicate_equality_tests.rs"]
mod predicate_equality_tests;

#[cfg(test)]
#[path = "id_filter_tests.rs"]
mod id_filter_tests;

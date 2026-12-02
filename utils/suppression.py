"""
Small-cell pooling for published distributions.

The app used to roll every category below 11 into one "Suppressed (n<11)" bucket and
publish that bucket's count. When the bucket itself is below 11 that publishes a small
number, and when only one category was rolled in it publishes that category's exact
count under a different name. 25 buckets in the v0.3.0 snapshots did this.

The rule here: categories below MIN_CELL are pooled, and if the pool is still below
MIN_CELL the next smallest categories are folded in until it is not. The pool is then
always at least MIN_CELL and always holds at least two categories, so neither a small
count nor any single category inside it can be read off or worked out by subtraction.
If everything together is still below MIN_CELL, the pool's count is withheld (None).

A pool of small categories only is labelled with POOL_LABEL, which keeps the word
"Suppressed" because chart code filters on it. A pool that had to absorb a reportable
category is named after that category, so it still charts and still reads.
"""

from __future__ import annotations

MIN_CELL = 11
POOL_LABEL = "Suppressed (combined small categories)"
_OLD_LABEL_PREFIX = "Suppressed"


def _is_pool(label: str) -> bool:
    return str(label).startswith(_OLD_LABEL_PREFIX)


def pool_small(counts: dict, min_cell: int = MIN_CELL) -> dict:
    """
    Apply the pooling rule to a {category: count} mapping.

    An existing pooled bucket (from an older snapshot) is treated as one small
    category, so the function also repairs already-published distributions.
    Zero counts are kept: an empty category discloses nothing.

    When a reportable category has to be folded in to bring the pool up to
    min_cell, the pool is named after it, e.g. "Female (incl. categories under 11)",
    so the figure stays readable instead of becoming an anonymous bucket.
    """
    small = {k: v for k, v in counts.items()
             if v is not None and (_is_pool(k) or 0 < v < min_cell)}
    if not small:
        return dict(counts)
    pooled = set(small)
    pool = sum(small.values())
    # An existing bucket of 11 or more already holds at least two categories (one
    # category under 11 cannot reach 11 alone), so it counts as two.
    members = len(pooled) + sum(1 for k in small if _is_pool(k) and small[k] >= min_cell)
    if members >= 2 and pool >= min_cell:
        out = {k: v for k, v in counts.items() if k not in pooled}
        out[POOL_LABEL] = int(pool)
        return out
    folded_named: list[str] = []
    rest = sorted(((v, k) for k, v in counts.items()
                   if k not in pooled and v is not None and v > 0), key=lambda t: t[0])
    # Fold in more categories until the pool is big enough and holds at least two.
    while (pool < min_cell or members < 2) and rest:
        v, k = rest.pop(0)
        pooled.add(k)
        members += 1
        folded_named.append(str(k))
        pool += v
    ok = pool >= min_cell and members >= 2
    if folded_named and ok:
        label = f"{' or '.join(folded_named)} (incl. categories under {min_cell})"
    else:
        label = POOL_LABEL
    out = {k: v for k, v in counts.items() if k not in pooled}
    out[label] = int(pool) if ok else None
    return out


def pool_small_rows(rows: list, count_key: str = "count",
                    pct_keys: tuple = ("pct", "pct_of_responders", "percentage"),
                    min_cell: int = MIN_CELL, label_key: str = "label") -> list:
    """The same rule for a list of {label_key: ..., count_key: ...} rows."""
    by_label = {r[label_key]: r.get(count_key) for r in rows}
    pooled_counts = pool_small(by_label, min_cell)
    if pooled_counts == by_label:
        return rows
    kept = [r for r in rows if r[label_key] in pooled_counts]
    gone = [r for r in rows if r[label_key] not in pooled_counts]
    new_label = next(k for k in pooled_counts if k not in by_label)
    pool_row = {label_key: new_label, count_key: pooled_counts[new_label],
                "suppressed": new_label == POOL_LABEL}
    for pk in pct_keys:
        if any(pk in r for r in gone):
            total = sum(r.get(pk) or 0 for r in gone)
            pool_row[pk] = round(total, 1) if pool_row[count_key] is not None else None
    return kept + [pool_row]


def merge_small_periods(counts: list, min_cell: int = MIN_CELL) -> list:
    """
    Merge consecutive time periods until every published bin holds at least min_cell.

    counts: ordered list of (period_start, period_end, count), e.g. calendar quarters.
    Returns [(start, end, count), ...]. A short tail below min_cell is folded into the
    bin before it. If the whole series is below min_cell, one bin with count None.

    Merging, not hiding, keeps the series complete, so the bins always sum to the
    published total and no hidden period can be recovered by subtraction.
    """
    bins, cur = [], None
    for start, end, n in counts:
        if cur is None:
            cur = [start, end, n]
        else:
            cur[1], cur[2] = end, cur[2] + n
        if cur[2] >= min_cell:
            bins.append(tuple(cur))
            cur = None
    if cur is not None and cur[2] > 0:
        if bins:
            s, _e, n = bins.pop()
            bins.append((s, cur[1], n + cur[2]))
        else:
            bins.append((cur[0], cur[1], None))
    return bins


# ---------------------------------------------------------------------------
# One rule for a whole snapshot, run as the last step before a file is written.
# ---------------------------------------------------------------------------

COUNT_KEYS = ("count", "patients", "patient_count", "participants", "responders")
PCT_KEYS = ("pct", "pct_of_responders", "percentage", "pct_of_participants", "pct_of_assessed")
EXEMPT_LABELS = {"No ambulation data"}  # data completeness, not a participant trait
_SITE_HINT = ("site", "facilit")
import re as _re
_STAT_KEY = _re.compile(r"mean|median|std|^sd$|min|max|q1|q3|iqr|pct|percent|rate|avg|"
                        r"total|years|days|months|score|available|records|fields", _re.I)
# Participant totals published under their own names.
_TOTAL_KEY = _re.compile(r"^total_(patients|participants|on_|with_)|^excluded_total$|"
                         r"^total_flags$|_patients$|_participants$", _re.I)
_ORDERED_HINT = ("age", "year", "duration", "interval", "band", "histogram", "bins")


def _small(v, min_cell):
    return isinstance(v, int) and not isinstance(v, bool) and 0 < v < min_cell


def _row_count_key(rows):
    if not rows or not all(isinstance(r, dict) for r in rows):
        return None
    for k in COUNT_KEYS:
        if all(k in r for r in rows):
            return k
    return None


def _row_label_key(rows):
    for k in ("label", "subtype", "category", "name", "value"):
        if all(isinstance(r.get(k), str) for r in rows):
            return k
    return None


def _hide_rows(rows, ck, min_cell):
    """Blank small counts in rows that cannot be merged (sites). At least two are
    hidden and together they hold at least min_cell, so none can be worked out."""
    small = [r for r in rows if _small(r.get(ck), min_cell)]
    if not small:
        return rows
    hidden = {id(r) for r in small}
    rest = sorted((r for r in rows if id(r) not in hidden and (r.get(ck) or 0) > 0),
                  key=lambda r: r[ck])
    total = sum(r[ck] for r in small)
    while (len(hidden) < 2 or total < min_cell) and rest:
        r = rest.pop(0)
        hidden.add(id(r))
        total += r[ck]
    for r in rows:
        if id(r) in hidden:
            r[ck] = None
            r["suppressed"] = True
            for pk in PCT_KEYS:
                if pk in r:
                    r[pk] = None
            if isinstance(r.get("by_disease"), dict):
                r["by_disease"] = {k: None for k in r["by_disease"]}
    return rows


def _merge_ordered_rows(rows, ck, lk, min_cell):
    """Adjacent bins (age bands, years) are merged rather than pooled out of order."""
    merged = merge_small_periods([(r[lk], r[lk], r[ck] or 0) for r in rows], min_cell)
    out = []
    for start, end, n in merged:
        label = start if start == end else f"{start} to {end}"
        out.append({lk: label, ck: n})
    return out


def enforce_min_cell(obj, min_cell: int = MIN_CELL, _path: str = ""):
    """
    Return a copy of a snapshot in which no participant count from 1 to min_cell-1
    survives, whatever shape it is in:

    - {category: count} maps and lists of labelled rows: small categories pooled
      (pool_small / pool_small_rows), so the rows still sum to their total
    - ordered bins (age bands and the like): adjacent bins merged
    - per-site rows: small counts blanked, at least two together and at least
      min_cell between them
    - a lone measure ({"count": 4, "pct": ...}): count and percentage blanked

    Labels in EXEMPT_LABELS describe data completeness and are left alone.
    """
    path = _path.lower()
    site_ctx = any(h in path for h in _SITE_HINT)
    if isinstance(obj, list):
        ck = _row_count_key(obj)
        if ck:
            lk = _row_label_key(obj)
            if any(_small(r.get(ck), min_cell) and r.get(lk) not in EXEMPT_LABELS for r in obj):
                if site_ctx or lk is None:
                    obj = _hide_rows([dict(r) for r in obj], ck, min_cell)
                elif any(h in path.rsplit(".", 1)[-1] for h in _ORDERED_HINT):
                    obj = _merge_ordered_rows(obj, ck, lk, min_cell)
                elif not any(r.get(lk) in EXEMPT_LABELS for r in obj):
                    obj = pool_small_rows(obj, count_key=ck, min_cell=min_cell, label_key=lk)
        return [enforce_min_cell(v, min_cell, f"{_path}[]") for v in obj]
    if isinstance(obj, dict):
        vals = list(obj.values())
        # A {category: count} map: whole numbers only, and no key that names a
        # statistic, so {"mean": 3, "median": 2} summaries are never pooled.
        numeric_map = vals and all(
            (isinstance(v, int) and not isinstance(v, bool)) or v is None for v in vals) \
            and not any(_STAT_KEY.search(str(k)) for k in obj)
        if numeric_map and any(_small(v, min_cell) for v in vals) and \
                not any(k in COUNT_KEYS or k in PCT_KEYS for k in obj):
            if site_ctx:
                rows = [{"k": k, "count": v} for k, v in obj.items()]
                rows = _hide_rows(rows, "count", min_cell)
                return {r["k"]: r["count"] for r in rows}
            return pool_small(obj, min_cell)
        out = {}
        for k, v in obj.items():
            out[k] = enforce_min_cell(v, min_cell, f"{_path}.{k}")
        for ck in list(COUNT_KEYS) + [k for k in out if _TOTAL_KEY.search(str(k))]:
            if _small(out.get(ck), min_cell) and out.get("label") not in EXEMPT_LABELS:
                out[ck] = None
                out["suppressed"] = True
                for pk in PCT_KEYS:
                    if pk in out:
                        out[pk] = None
        return out
    return obj

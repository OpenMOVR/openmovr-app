#!/usr/bin/env python3
"""
Generate Database Statistics Snapshot

Creates a JSON file with commonly-requested database statistics that can be
quickly queried without running full analyses.

Usage:
    python scripts/generate_stats_snapshot.py
    python scripts/generate_stats_snapshot.py --output stats/current_stats.json

This creates a snapshot with:
- Total patient counts (MOVR vs USNDR)
- Disease-specific patient counts
- Enrollment statistics
- Facility distribution
- Data completeness metrics
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import argparse
import pandas as pd

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.suppression import pool_small, pool_small_rows, merge_small_periods, enforce_min_cell  # noqa: E402

from src.analytics.cohorts import get_base_cohort, get_disease_counts
from src.config import get_config


def _public_cohort_stats(base_cohort) -> dict:
    """Cohort composition for publication: the two in-cohort groups only. The full
    participation summary (flag disagreements, excluded groups) stays internal."""
    part = base_cohort.get('participation')
    if part is None:
        return None
    inc = part[part['in_data_hub']]
    # Person-level data names who has USNDR visits. Dates alone also pick up earlier
    # visits a site entered under the MOVR protocol, which are not USNDR history.
    history = Path(__file__).parent.parent / "data" / "person_history.parquet"
    if history.exists():
        # Release 1.0 coding. SAME_RECORD and LINKED_RECORD have USNDR visits.
        # ENROLLED_NO_VISITS carry the vendor's usndr flag with no USNDR visits, so
        # which study they belong to is under review. NO is MOVR Data Hub only.
        hist = pd.read_parquet(history).set_index('FACPATID')['person_usndr_history']
        hist = hist.reindex(inc.index)
        carried = int(hist.isin(['SAME_RECORD', 'LINKED_RECORD']).sum())
        under_review = int((hist == 'ENROLLED_NO_VISITS').sum())
        only = int((hist == 'NO').sum())
    else:
        carried = int((inc['group'] == 'carried_over').sum())
        under_review, only = None, None
    return {
        "definition": "People with at least one visit on or after 2019-01-01",
        "new_to_data_hub": len(inc) - carried,
        "carried_over_from_usndr": carried,
        "movr_data_hub_only": only,
        "study_under_review": under_review,
    }


def generate_snapshot(include_usndr: bool = False) -> dict:
    """
    Generate comprehensive statistics snapshot.

    Args:
        include_usndr: Whether to include USNDR-only participants in counts

    Returns:
        Dictionary with all snapshot statistics
    """

    print("🔄 Generating database statistics snapshot...")

    # Load base cohort (MOVR only by default)
    base_cohort = get_base_cohort(include_usndr=include_usndr)
    enrollment_corrections = _correct_enrollment_dates(base_cohort)
    legacy_sites_merged = _merge_legacy_site_ids(base_cohort)
    _harmonize_disease(base_cohort)  # counts stay internal (a count of 1 is not published)

    # Get disease distribution
    disease_counts_df = get_disease_counts(base_cohort)

    # Build snapshot
    snapshot = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "generated_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "includes_usndr": include_usndr,
            "cohort_type": "MOVR + USNDR" if include_usndr else "MOVR Data Hub (data from 2019-01-01)",
            "cohort_definition": None if include_usndr else base_cohort.get('definition'),
            "enrollment_date_corrections": enrollment_corrections,
            "legacy_site_ids_merged": legacy_sites_merged,
            "disease_source": "Diagnosis form (dstype); Encounters and Demographics aligned to it",
        },

        "enrollment": {
            "total_patients": base_cohort['count'],
            "description": "Patients with validated enrollment (Demographics + Diagnosis + Encounters)",
            "validation_stats": base_cohort['stats']['validation_stats'],
            "movr_stats": _public_cohort_stats(base_cohort) if not include_usndr else None
        },

        "disease_distribution": {
            "total_with_disease_data": int(disease_counts_df['patient_count'].sum()) if not disease_counts_df.empty else 0,
            "diseases": disease_counts_df.to_dict('records') if not disease_counts_df.empty else [],
            "disease_summary": {
                row['disease']: {
                    "count": int(row['patient_count']),
                    "percentage": float(row['percentage'])
                }
                for _, row in disease_counts_df.iterrows()
            } if not disease_counts_df.empty else {}
        },

        "facilities": {
            "total_facilities": base_cohort['facility_info'].get('total_facilities', 0),
            # Strip facility names from public snapshot - names only
            # available via provisioned access + live Excel metadata
            "all_facilities": [
                {
                    "FACILITY_DISPLAY_ID": f.get("FACILITY_DISPLAY_ID"),
                    "patient_count": f.get("patient_count"),
                }
                for f in (base_cohort['facility_info'].get('facilities', []) if base_cohort['facility_info'] else [])
            ],
            "site_locations": _build_site_geography(base_cohort),
        },

        "disease_type_distribution": {
            "dstype_counts": base_cohort.get('dstype_counts', {}),
            "description": "Disease types as coded in dstype field"
        },

        "data_availability": {
            "demographics_records": len(base_cohort['demographics']),
            "diagnosis_records": len(base_cohort['diagnosis']),
            "encounter_records": len(base_cohort['encounters']),
            "medication_records": len(base_cohort['medications'])
        },

        "longitudinal": _compute_longitudinal_stats(base_cohort),

        "enrollment_timeline": _compute_enrollment_timeline(base_cohort),

        "clinical_availability": _compute_clinical_availability(base_cohort),

        "disease_profiles": _compute_disease_profiles(base_cohort),

        "community_profile": _compute_community_profile(base_cohort),
    }

    return snapshot


# Disease → diagnosis-age field (in the diagnosis table)
_DIAG_AGE_FIELDS = {
    'ALS': 'alsdgnag',
    'DMD': 'dmddgnag',
    'BMD': 'bmddgnag',
    'SMA': 'smadgnag',
    'LGMD': 'lgdgag',
    'FSHD': 'fshdgnag',
}


def _compute_disease_profiles(base_cohort: dict) -> dict:
    """Compute per-disease demographic overview and diagnosis profile snapshots."""
    demo = base_cohort['demographics']
    diag = base_cohort['diagnosis']
    enc = base_cohort['encounters']
    if demo.empty or 'dstype' not in demo.columns:
        return {}

    _NULL_LIKE = {'', '0', 'nan', 'none', 'null', 'n/a', 'na'}

    def _value_counts(series, top_n=15):
        """Return value counts as list of {label, count} dicts."""
        vals = series.dropna()
        vals = vals[~vals.astype(str).str.strip().str.lower().isin(_NULL_LIKE)]
        if vals.empty:
            return []
        vc = vals.value_counts().head(top_n)
        return [{"label": str(k), "count": int(v)} for k, v in vc.items()]

    def _race_counts(series, top_n=15, min_cell=11):
        """Clean race/ethnicity with HIPAA small-cell suppression.

        - Single selection → kept as-is
        - Multiple selections → 'Multiracial'
        - Categories with n < min_cell → rolled into 'Suppressed (n<11)'
        """
        vals = series.dropna()
        vals = vals[vals.astype(str).str.strip() != '']
        if vals.empty:
            return []

        def _clean_race(v):
            parts = [p.strip() for p in str(v).split(',')]
            parts = [p for p in parts
                     if p and not p.lower().startswith('specify:')]
            if len(parts) == 0:
                return None
            if len(parts) == 1:
                return parts[0]
            return 'Multiracial'

        cleaned = vals.map(_clean_race).dropna()
        if cleaned.empty:
            return []
        vc = cleaned.value_counts()
        # HIPAA small-cell suppression: categories with n < 11 → grouped
        pooled = pool_small({str(k): int(v) for k, v in vc.items()}, min_cell)
        result = sorted(pooled.items(), key=lambda kv: -(kv[1] or 0))[:top_n]
        return [{"label": k, "count": v} for k, v in result]

    def _insurance_counts(series, top_n=15):
        """Return insurance value counts after splitting multi-select entries."""
        vals = series.dropna()
        vals = vals[vals.astype(str).str.strip() != '']
        if vals.empty:
            return []
        # Split comma-separated entries and explode
        exploded = vals.str.split(',').explode().str.strip()
        # Remove "specify:" free-text entries and blanks
        exploded = exploded[~exploded.str.contains('specify:', case=False, na=False)]
        exploded = exploded[exploded != '']
        if exploded.empty:
            return []
        vc = exploded.value_counts().head(top_n)
        return [{"label": str(k), "count": int(v)} for k, v in vc.items()]

    def _age_histogram(dob_series, enrol_series):
        """Compute age-at-enrollment histogram bins."""
        try:
            dob = pd.to_datetime(dob_series, format='mixed', dayfirst=False)
            enrol = pd.to_datetime(enrol_series, format='mixed', dayfirst=False)
            ages = ((enrol - dob).dt.days / 365.25).dropna()
            ages = ages[(ages >= 0) & (ages <= 110)]
            if ages.empty:
                return []
            bins = [0, 5, 10, 18, 30, 40, 50, 60, 70, 80, 110]
            labels = ['0-4', '5-9', '10-17', '18-29', '30-39', '40-49',
                      '50-59', '60-69', '70-79', '80+']
            cut = pd.cut(ages, bins=bins, labels=labels, include_lowest=True)
            vc = cut.value_counts().sort_index()
            return [{"label": str(k), "count": int(v)} for k, v in vc.items() if v > 0]
        except Exception:
            return []

    def _numeric_age_histogram(series, bins=None, labels=None):
        """Compute a histogram from a numeric age column (already in years)."""
        try:
            ages = pd.to_numeric(series, errors='coerce').dropna()
            ages = ages[(ages >= 0) & (ages <= 110)]
            if ages.empty:
                return []
            if bins is None:
                bins = [0, 5, 10, 18, 30, 40, 50, 60, 70, 80, 110]
                labels = ['0-4', '5-9', '10-17', '18-29', '30-39', '40-49',
                          '50-59', '60-69', '70-79', '80+']
            cut = pd.cut(ages, bins=bins, labels=labels, include_lowest=True)
            vc = cut.value_counts().sort_index()
            return [{"label": str(k), "count": int(v)} for k, v in vc.items() if v > 0]
        except Exception:
            return []

    # Disease-specific diagnosis fields to snapshot
    _DIAGNOSIS_FIELDS = {
        'ALS': [
            {'field': 'escorial', 'label': 'El Escorial Criteria'},
            {'field': 'bdypt', 'label': 'Body Regions First Affected'},
            {'field': 'genemut', 'label': 'Gene Mutation'},
            {'field': 'famhst', 'label': 'Family History'},
            {'field': 'alsonsag', 'label': 'Age at Symptom Onset', 'numeric': True},
            {'field': 'alsdgnag', 'label': 'Age at Diagnosis', 'numeric': True},
        ],
        'DMD': [
            {'field': 'dmdgntcf', 'label': 'Genetic Confirmation'},
            {'field': 'dmdgnrpt', 'label': 'Genetic Report Available'},
            {'field': 'dmdmscbp', 'label': 'Muscle Biopsy'},
            {'field': 'dmddysdf', 'label': 'Dystrophin Deficiency'},
            {'field': 'dnads', 'label': 'DNA Dosage Analysis'},
            {'field': 'exontype', 'label': 'Exon Type'},
            {'field': 'frametype', 'label': 'Frame Type'},
            {'field': 'dmdfam', 'label': 'Family History'},
            {'field': 'dmddgnag', 'label': 'Age at Diagnosis', 'numeric': True},
        ],
        'BMD': [
            {'field': 'bmdgntcf', 'label': 'Genetic Confirmation'},
            {'field': 'bmdgnrpt', 'label': 'Genetic Report Available'},
            {'field': 'bmdmscbp', 'label': 'Muscle Biopsy'},
            {'field': 'bmddysdf', 'label': 'Dystrophin Deficiency'},
            {'field': 'dnads', 'label': 'DNA Dosage Analysis'},
            {'field': 'exontype', 'label': 'Exon Type'},
            {'field': 'frametype', 'label': 'Frame Type'},
            {'field': 'bmdfam', 'label': 'Family History'},
            {'field': 'bmddgnag', 'label': 'Age at Diagnosis', 'numeric': True},
        ],
        'SMA': [
            {'field': 'smadgmad', 'label': 'Initial Method of Diagnosis'},
            {'field': 'smaclass', 'label': 'SMA Classification'},
            {'field': 'smadgcnf', 'label': 'Genetic Confirmation'},
            {'field': 'smn1cn', 'label': 'SMN1 Copy Number'},
            {'field': 'smn2mutn', 'label': 'SMN2 Copy Number'},
            {'field': 'nonsma', 'label': 'Non-SMN SMA'},
            {'field': 'nwfammbr', 'label': 'Family History'},
            {'field': 'smadgnag', 'label': 'Age at Diagnosis', 'numeric': True},
        ],
        'LGMD': [
            {'field': 'lgtype', 'label': 'LGMD Subtype', 'top_n': 20},
            {'field': 'lggntcf', 'label': 'Genetic Confirmation'},
            {'field': 'lgidvar', 'label': 'Gene/Protein'},
            {'field': 'lgmscbp', 'label': 'Muscle Biopsy'},
            {'field': 'sym1st', 'label': 'First Symptoms'},
            {'field': 'lgfam', 'label': 'Family History'},
            {'field': 'lgdgag', 'label': 'Age at Diagnosis', 'numeric': True},
            {'field': 'dymonag', 'label': 'Symptom Onset Age', 'numeric': True},
        ],
        'FSHD': [
            {'field': 'fshdel', 'label': '4q35 Deletion'},
        ],
        'Pompe': [],
    }

    profiles = {}
    all_diseases = sorted(demo['dstype'].dropna().unique())

    for disease in all_diseases:
        ds_pts = set(demo.loc[demo['dstype'] == disease, 'FACPATID'])
        ds_demo = demo[demo['FACPATID'].isin(ds_pts)]
        ds_diag = diag[diag['FACPATID'].isin(ds_pts)] if not diag.empty else pd.DataFrame()

        # Consolidate education level (use first non-null across form versions)
        _edu = None
        if 'edulvl' in ds_demo.columns:
            _edu = ds_demo['edulvl']
        for _alt in ('edulvl1', 'edulvl2'):
            if _alt in ds_demo.columns and _edu is not None:
                _edu = _edu.fillna(ds_demo[_alt])
            elif _alt in ds_demo.columns:
                _edu = ds_demo[_alt]

        profile = {
            "patient_count": len(ds_pts),
            "demographics": {
                "gender": _value_counts(ds_demo['gender']) if 'gender' in ds_demo.columns else [],
                "ethnicity": _race_counts(ds_demo['ethnic']) if 'ethnic' in ds_demo.columns else [],
                "age_at_enrollment": _age_histogram(
                    ds_demo.get('dob', pd.Series(dtype='object')),
                    ds_demo.get('enroldt', pd.Series(dtype='object')),
                ),
                "age_at_diagnosis": (
                    _numeric_age_histogram(ds_diag[_DIAG_AGE_FIELDS[disease]])
                    if disease in _DIAG_AGE_FIELDS and not ds_diag.empty
                    and _DIAG_AGE_FIELDS[disease] in ds_diag.columns
                    else []
                ),
                "health_insurance": _insurance_counts(ds_demo['hltin']) if 'hltin' in ds_demo.columns else [],
                "education_level": _value_counts(_edu) if _edu is not None else [],
                "employment_status": _value_counts(ds_demo['employ']) if 'employ' in ds_demo.columns else [],
            },
            "diagnosis": [],
        }

        # Disease-specific diagnosis distributions
        for fdef in _DIAGNOSIS_FIELDS.get(disease, []):
            field = fdef['field']
            if ds_diag.empty or field not in ds_diag.columns:
                continue
            top_n = fdef.get('top_n', 15)
            if fdef.get('numeric'):
                # For numeric fields, compute summary stats.
                # Filter to plausible age range (0-110) to exclude data
                # entry errors (e.g. negative onset ages).
                vals = pd.to_numeric(ds_diag[field], errors='coerce').dropna()
                excluded = int(((vals < 0) | (vals > 110)).sum())
                vals = vals[(vals >= 0) & (vals <= 110)]
                if not vals.empty:
                    entry = {
                        "field": field,
                        "label": fdef['label'],
                        "type": "numeric",
                        "n": int(len(vals)),
                        "mean": round(float(vals.mean()), 1),
                        "median": round(float(vals.median()), 1),
                        "min": round(float(vals.min()), 1),
                        "max": round(float(vals.max()), 1),
                    }
                    if excluded > 0:
                        entry["excluded_out_of_range"] = excluded
                    profile["diagnosis"].append(entry)
            else:
                counts = _value_counts(ds_diag[field], top_n=top_n)
                if counts:
                    profile["diagnosis"].append({
                        "field": field,
                        "label": fdef['label'],
                        "type": "categorical",
                        "values": counts,
                    })

        # Clinical encounter fields (per-patient: first/last encounter)
        _CLINICAL_ENC_FIELDS = {
            'DMD': [
                {'field': 'glcouse', 'label': 'Steroid Use (at Enrollment)', 'per_patient': 'first'},
                {'field': 'glcouse', 'label': 'Steroid Use (Last Encounter)', 'per_patient': 'last'},
            ],
        }
        ds_enc = enc[enc['FACPATID'].isin(ds_pts)] if not enc.empty else pd.DataFrame()
        for cdef in _CLINICAL_ENC_FIELDS.get(disease, []):
            cfield = cdef['field']
            if ds_enc.empty or cfield not in ds_enc.columns:
                continue
            if 'FACPATID' not in ds_enc.columns or 'encntdt' not in ds_enc.columns:
                continue
            enc_sorted = ds_enc.copy()
            enc_sorted['encntdt'] = pd.to_datetime(enc_sorted['encntdt'], errors='coerce')
            enc_sorted = enc_sorted.dropna(subset=['encntdt']).sort_values('encntdt')
            if cdef['per_patient'] == 'first':
                deduped = enc_sorted.groupby('FACPATID').first().reset_index()
            else:
                deduped = enc_sorted.groupby('FACPATID').last().reset_index()
            counts = _value_counts(deduped[cfield])
            if counts:
                profile["diagnosis"].append({
                    "field": cfield,
                    "label": cdef['label'],
                    "type": "categorical",
                    "values": counts,
                })

        # --- Demographics field count & completeness (excluding system columns) ---
        _SYSTEM_COLS = {
            'CASE_ID', 'PATIENT_DISPLAY_ID', 'MASTER_PATIENT_ID',
            'FACILITY_DISPLAY_ID', 'FACILITY_NAME', 'FACPATID',
            'SCHEDULED_FORM_NAME', 'FORM_VERSION', 'FORM_STATUS',
            'CREATED_DT', 'MODIFIED_DT', 'CREATED_BY', 'UPDATED_BY',
            'UPLOADED_BY', 'Access Case', 'usndr',
        }
        clinical_cols = [c for c in ds_demo.columns
                         if c not in _SYSTEM_COLS and not c.endswith('.P')]
        fields_with_data = [c for c in clinical_cols if ds_demo[c].notna().any()]
        completeness = (
            round(float(ds_demo[clinical_cols].notna().mean().mean()) * 100, 1)
            if clinical_cols else 0
        )
        profile["demographics_field_count"] = len(fields_with_data)
        profile["demographics_completeness_pct"] = completeness

        profiles[disease] = profile

    print(f"   Disease profiles: {len(profiles)} diseases computed")
    return profiles


# ---------------------------------------------------------------------------
# Community profile (study-wide demographics, insurance, minimum diagnosis)
# ---------------------------------------------------------------------------

# Values in the health-insurance multi-select that carry no coverage
# information. A participant whose only selections are these is counted as
# a non-responder rather than as "uninsured".
_INSURANCE_NON_INFORMATIVE = {'unknown', 'not reported'}

# Canonical insurance labels, in display order.
_INSURANCE_ORDER = [
    'Medicaid',
    'Medicare',
    'Private or group health insurance',
    'Employer-Sponsored Disability Insurance',
    "Veteran's Administration Benefits / Military Insurance",
    'No Insurance/Self-pay',
    'Other',
]

_PUBLIC_INSURANCE = {
    'Medicaid',
    'Medicare',
    "Veteran's Administration Benefits / Military Insurance",
}

# Per-disease genetic-confirmation field. ALS and FSHD collect confirmation
# differently (genemut / fshdel) and are reported separately, not here.
_GENETIC_CONFIRMATION_FIELDS = {
    'DMD': 'dmdgntcf',
    'BMD': 'bmdgntcf',
    'SMA': 'smadgcnf',
    'LGMD': 'lggntcf',
    'Pompe': 'pomgntcf',
}

_MIN_CELL = 11


def _insurance_tokens(value) -> list:
    """Split one hltin cell into canonical insurance labels.

    ``hltin`` is a comma-joined multi-select. Free-text "Other, specify:"
    entries split into two fragments on the comma, so both are folded back
    into a single 'Other'.
    """
    if value is None:
        return []
    parts = [p.strip() for p in str(value).split(',')]
    tokens = []
    for p in parts:
        if not p or p.lower() in {'nan', 'none', 'null'}:
            continue
        if p.lower().startswith('other') or p.lower() == 'specify:':
            tokens.append('Other')
        else:
            tokens.append(p)
    # De-duplicate while preserving order
    seen = set()
    out = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _insurance_frame(demo):
    """Return a per-participant frame with insurance tokens and age band."""
    d = demo.drop_duplicates('FACPATID').copy()

    d['_tokens'] = d['hltin'].map(_insurance_tokens) if 'hltin' in d.columns \
        else [[] for _ in range(len(d))]

    def _informative(tokens):
        return bool(tokens) and not all(
            t.lower() in _INSURANCE_NON_INFORMATIVE for t in tokens
        )

    d['_responded'] = d['_tokens'].map(_informative)

    # Age at enrollment, used for the age-band cut
    try:
        dob = pd.to_datetime(d.get('dob'), format='mixed', errors='coerce')
        enrol = pd.to_datetime(d.get('enroldt'), format='mixed', errors='coerce')
        age = (enrol - dob).dt.days / 365.25
        age = age.where((age >= 0) & (age <= 110))
    except Exception:
        age = pd.Series([None] * len(d), index=d.index)
    d['_age'] = age

    return d


_AGE_BANDS = [
    ('Under 19', 0, 19),
    ('19-64', 19, 65),
    ('65 and over', 65, 111),
]

# Named disease groupings reported alongside the per-disease breakdown.
# ALS is separated out because it is roughly half the registry, is
# adult-onset, and is predominantly Medicare-covered -- so a study-wide
# percentage is driven by ALS and describes the other six conditions poorly.
# Each grouping carries its own definition so a cited figure is unambiguous.
_DISEASE_GROUPS = [
    ('All participants',
     'Every participant in the cohort, all seven disease types',
     None),
    ('Muscular dystrophies, SMA and Pompe disease',
     'All disease types except ALS (DMD, BMD, LGMD, FSHD, SMA, Pompe)',
     lambda ds: ds != 'ALS'),
    ('Duchenne, Becker and SMA',
     'The predominantly pediatric-onset conditions (DMD, BMD, SMA)',
     lambda ds: ds in ('DMD', 'BMD', 'SMA')),
    ('ALS only',
     'Amyotrophic lateral sclerosis',
     lambda ds: ds == 'ALS'),
]


def _insurance_breakdown(frame, min_cell=_MIN_CELL) -> dict:
    """Summarise insurance for one group of participants.

    Percentages use the number of participants who gave an informative
    answer as the denominator, not the group size. Categories below
    ``min_cell`` are suppressed per HIPAA small-cell policy.
    """
    participants = int(len(frame))
    responders_frame = frame[frame['_responded']]
    responders = int(len(responders_frame))

    result = {
        "participants": participants,
        "responders": responders,
        "no_informative_response": participants - responders,
        "categories": [],
        "measures": {},
    }
    if responders == 0:
        return result

    token_sets = list(responders_frame['_tokens'])

    counts = {}
    for tokens in token_sets:
        for t in tokens:
            if t.lower() in _INSURANCE_NON_INFORMATIVE:
                continue
            counts[t] = counts.get(t, 0) + 1

    ordered = [lbl for lbl in _INSURANCE_ORDER if lbl in counts]
    ordered += sorted(k for k in counts if k not in _INSURANCE_ORDER)

    suppressed = 0
    for lbl in ordered:
        n = counts[lbl]
        if n < min_cell:
            suppressed += n
            continue
        result["categories"].append({
            "label": lbl,
            "count": int(n),
            "pct_of_responders": round(n / responders * 100, 1),
        })
    if suppressed:
        result["categories"].append({
            "label": f"Suppressed (n<{min_cell})",
            "count": int(suppressed),
            "pct_of_responders": round(suppressed / responders * 100, 1),
            "suppressed": True,
        })
    result["categories"] = pool_small_rows(result["categories"], min_cell=min_cell)

    def _measure(pred):
        n = sum(1 for tokens in token_sets if pred(tokens))
        return {
            "count": int(n),
            "pct_of_responders": round(n / responders * 100, 1),
            "suppressed": bool(n < min_cell),
        }

    result["measures"] = {
        "medicaid": _measure(lambda t: 'Medicaid' in t),
        "medicare": _measure(lambda t: 'Medicare' in t),
        "any_public": _measure(lambda t: any(x in _PUBLIC_INSURANCE for x in t)),
        "private_or_group": _measure(
            lambda t: 'Private or group health insurance' in t),
        "medicaid_and_medicare": _measure(
            lambda t: 'Medicaid' in t and 'Medicare' in t),
        "uninsured_self_pay": _measure(lambda t: 'No Insurance/Self-pay' in t),
    }
    return result


def _compute_community_profile(base_cohort: dict) -> dict:
    """Compute study-wide demographics, insurance and minimum diagnosis.

    Everything here is aggregated across all disease types, which is what
    the per-disease ``disease_profiles`` section cannot answer. Health
    insurance is broken out three ways -- overall, by disease and by age
    band at enrollment -- because the mix differs sharply between them.
    """
    demo = base_cohort['demographics']
    diag = base_cohort['diagnosis']
    if demo.empty:
        return {}

    frame = _insurance_frame(demo)

    # --- Cohort description -------------------------------------------------
    enrol = pd.to_datetime(frame.get('enroldt'), format='mixed', errors='coerce')
    facility_info = base_cohort.get('facility_info') or {}
    cohort = {
        "label": "MDA's MOVR Data Hub Study (also known as MDA MOVR 1.0)",
        "cohort_definition": (
            "Participants with validated enrollment (a record in "
            "Demographics, Diagnosis and Encounters) and at least one visit on or "
            "after January 1, 2019, including participants carried over from USNDR"
        ),
        "participants": int(frame['FACPATID'].nunique()),
        "diseases": sorted(frame['dstype'].dropna().unique().tolist())
        if 'dstype' in frame.columns else [],
        "facilities": int(facility_info.get('total_facilities', 0)),
        "enrollment_first": enrol.min().strftime('%Y-%m-%d')
        if enrol.notna().any() else None,
        "enrollment_last": enrol.max().strftime('%Y-%m-%d')
        if enrol.notna().any() else None,
    }

    # --- Study-wide demographics -------------------------------------------
    def _vc(series, top_n=15):
        vals = series.dropna()
        vals = vals[~vals.astype(str).str.strip().str.lower().isin(
            {'', '0', 'nan', 'none', 'null', 'n/a', 'na'})]
        if vals.empty:
            return []
        vc = vals.value_counts().head(top_n)
        total = int(vc.sum())
        out = []
        suppressed = 0
        for k, v in vc.items():
            if int(v) < _MIN_CELL:
                suppressed += int(v)
                continue
            out.append({"label": str(k), "count": int(v),
                        "pct": round(int(v) / total * 100, 1)})
        if suppressed:
            out.append({"label": f"Suppressed (n<{_MIN_CELL})",
                        "count": suppressed,
                        "pct": round(suppressed / total * 100, 1),
                        "suppressed": True})
        return pool_small_rows(out)

    def _race(series):
        vals = series.dropna()
        vals = vals[vals.astype(str).str.strip() != '']
        if vals.empty:
            return []

        def _clean(v):
            parts = [p.strip() for p in str(v).split(',')]
            parts = [p for p in parts
                     if p and not p.lower().startswith('specify:')]
            if not parts:
                return None
            return parts[0] if len(parts) == 1 else 'Multiracial'

        cleaned = vals.map(_clean).dropna()
        if cleaned.empty:
            return []
        vc = cleaned.value_counts()
        total = int(vc.sum())
        out = []
        suppressed = int(vc[vc < _MIN_CELL].sum())
        for k, v in vc[vc >= _MIN_CELL].items():
            out.append({"label": str(k), "count": int(v),
                        "pct": round(int(v) / total * 100, 1)})
        if suppressed:
            out.append({"label": f"Suppressed (n<{_MIN_CELL})",
                        "count": suppressed,
                        "pct": round(suppressed / total * 100, 1),
                        "suppressed": True})
        return pool_small_rows(out)

    ages = frame['_age'].dropna()
    age_bins = [0, 5, 10, 18, 30, 40, 50, 60, 70, 80, 110]
    age_labels = ['0-4', '5-9', '10-17', '18-29', '30-39', '40-49',
                  '50-59', '60-69', '70-79', '80+']
    age_hist = []
    if not ages.empty:
        cut = pd.cut(ages, bins=age_bins, labels=age_labels,
                     include_lowest=True)
        vc = cut.value_counts().sort_index()
        age_hist = [{"label": str(k), "count": int(v)}
                    for k, v in vc.items() if int(v) > 0]

    _edu = None
    if 'edulvl' in frame.columns:
        _edu = frame['edulvl']
    for _alt in ('edulvl1', 'edulvl2'):
        if _alt in frame.columns:
            _edu = frame[_alt] if _edu is None else _edu.fillna(frame[_alt])

    demographics = {
        "gender": _vc(frame['gender']) if 'gender' in frame.columns else [],
        "race_ethnicity": _race(frame['ethnic'])
        if 'ethnic' in frame.columns else [],
        "age_at_enrollment": age_hist,
        "age_at_enrollment_summary": {
            "n": int(len(ages)),
            "mean": round(float(ages.mean()), 1) if not ages.empty else None,
            "median": round(float(ages.median()), 1) if not ages.empty else None,
            "min": round(float(ages.min()), 1) if not ages.empty else None,
            "max": round(float(ages.max()), 1) if not ages.empty else None,
        },
        "education_level": _vc(_edu) if _edu is not None else [],
        "employment_status": _vc(frame['employ'])
        if 'employ' in frame.columns else [],
    }

    # --- Health insurance ---------------------------------------------------
    insurance = {
        "field": "hltin",
        "question_label": "Health insurance type",
        "collected": "Self-reported at enrollment",
        "multi_select": True,
        "denominator_note": (
            "Percentages use participants who gave an informative answer as "
            "the denominator. Participants answering only 'Unknown' or 'Not "
            "Reported' are excluded. Participants may report more than one "
            "insurance type, so categories sum to more than 100%."
        ),
        "small_cell_policy": f"Counts below {_MIN_CELL} are suppressed.",
        "overall": _insurance_breakdown(frame),
        "by_disease": [],
        "by_age_band": [],
        "by_group": [],
    }

    if 'dstype' in frame.columns:
        for ds in sorted(frame['dstype'].dropna().unique()):
            sub = frame[frame['dstype'] == ds]
            entry = _insurance_breakdown(sub)
            entry["disease"] = str(ds)
            insurance["by_disease"].append(entry)

    for label, lo, hi in _AGE_BANDS:
        sub = frame[(frame['_age'] >= lo) & (frame['_age'] < hi)]
        if sub.empty:
            continue
        entry = _insurance_breakdown(sub)
        entry["band"] = label
        insurance["by_age_band"].append(entry)

    if 'dstype' in frame.columns:
        for label, definition, predicate in _DISEASE_GROUPS:
            sub = frame if predicate is None else \
                frame[frame['dstype'].map(
                    lambda ds: bool(pd.notna(ds)) and predicate(ds))]
            if sub.empty:
                continue
            entry = _insurance_breakdown(sub)
            entry["group"] = label
            entry["definition"] = definition
            insurance["by_group"].append(entry)

    unknown_age = frame[frame['_age'].isna()]
    if not unknown_age.empty:
        entry = _insurance_breakdown(unknown_age)
        entry["band"] = "Age not available"
        insurance["by_age_band"].append(entry)

    # --- Minimum diagnosis elements ----------------------------------------
    diagnosis = {
        "note": (
            "Diagnosis elements collected comparably across disease types. "
            "Age at diagnosis is restricted to plausible values (0-110 years)."
        ),
        "age_at_diagnosis": [],
        "genetic_confirmation": [],
    }

    if not diag.empty and 'dstype' in diag.columns:
        for ds in sorted(diag['dstype'].dropna().unique()):
            field = _DIAG_AGE_FIELDS.get(ds)
            if not field or field not in diag.columns:
                continue
            vals = pd.to_numeric(
                diag.loc[diag['dstype'] == ds, field], errors='coerce').dropna()
            vals = vals[(vals >= 0) & (vals <= 110)]
            if len(vals) < _MIN_CELL:
                continue
            diagnosis["age_at_diagnosis"].append({
                "disease": str(ds),
                "n": int(len(vals)),
                "mean": round(float(vals.mean()), 1),
                "median": round(float(vals.median()), 1),
                "min": round(float(vals.min()), 1),
                "max": round(float(vals.max()), 1),
            })

        for ds, field in _GENETIC_CONFIRMATION_FIELDS.items():
            if field not in diag.columns:
                continue
            s = diag.loc[diag['dstype'] == ds, field].astype(str).str.strip()
            s = s[(s != '') & (~s.str.lower().isin({'nan', 'none', 'null'}))]
            if s.empty:
                continue
            answered = s[~s.str.lower().isin({'unknown'})]
            if len(answered) < _MIN_CELL:
                continue
            # 'Yes - Laboratory confirmation' / 'Yes – In a family member' /
            # 'Yes' -- the dash character varies between disease forms.
            confirmed = int(answered.str.lower().str.startswith('yes').sum())
            diagnosis["genetic_confirmation"].append({
                "disease": str(ds),
                "field": field,
                "answered": int(len(answered)),
                "confirmed": confirmed,
                "pct": round(confirmed / len(answered) * 100, 1),
            })

    profile = {
        "cohort": cohort,
        "demographics": demographics,
        "health_insurance": insurance,
        "diagnosis_minimum": diagnosis,
    }

    ov = insurance["overall"]
    print(f"   Community profile: {cohort['participants']} participants, "
          f"{ov['responders']} insurance responders, "
          f"Medicaid {ov['measures']['medicaid']['pct_of_responders']}%")
    return profile

def _compute_longitudinal_stats(base_cohort: dict) -> dict:
    """Compute encounter longitudinality statistics.

    Metrics computed:
    - Basic encounter counts (total, per-patient mean/median, 3+/5+ thresholds)
    - Registry duration: enrollment to last encounter (observation period)
    - Inter-visit interval: consecutive encounter date gaps per participant,
      then population-level summary (median of per-participant medians)
    - Total person-years: sum of individual observation periods
    - Retention rates: % of participants enrolled ≥N years ago with encounter
      after the N-year mark
    - Active participants: those with encounter in last 12 months
    """
    enc = base_cohort['encounters']
    if enc.empty or 'FACPATID' not in enc.columns:
        return {}

    enc_per_pt = enc.groupby('FACPATID').size()

    stats = {
        "total_encounters": len(enc),
        "patients_with_encounters": int(enc['FACPATID'].nunique()),
        "mean_encounters_per_patient": round(float(enc_per_pt.mean()), 1),
        "std_encounters_per_patient": round(float(enc_per_pt.std()), 1),
        "median_encounters_per_patient": int(enc_per_pt.median()),
        "patients_3plus_encounters": int((enc_per_pt >= 3).sum()),
        "patients_5plus_encounters": int((enc_per_pt >= 5).sum()),
    }

    # --- Parse encounter dates once for reuse ---
    enc_dated = None
    if 'encntdt' in enc.columns:
        enc_dated = enc[['FACPATID', 'encntdt']].copy()
        enc_dated['encntdt'] = pd.to_datetime(enc_dated['encntdt'], errors='coerce')
        enc_dated = enc_dated.dropna(subset=['encntdt'])

    # --- Inter-visit interval ---
    # For each participant with ≥2 visits: sort encounter dates, compute
    # consecutive day gaps, take per-participant median interval.  Then
    # report population-level median (robust to outliers) and mean ± SD.
    ivi_overall = _compute_inter_visit_intervals(enc_dated)
    if ivi_overall:
        stats['inter_visit_interval'] = ivi_overall

    # --- Registry duration (enrollment to last encounter) ---
    duration_df = None
    demo = base_cohort.get('demographics', pd.DataFrame())
    # Reference date = data extract cutoff (not today).  All date-relative
    # metrics (retention, active participants) are measured against this.
    DATA_CUTOFF = pd.Timestamp('2025-04-01')
    stats['data_cutoff_date'] = DATA_CUTOFF.strftime('%Y-%m-%d')

    if (not demo.empty and 'enroldt' in demo.columns
            and 'FACPATID' in demo.columns and enc_dated is not None):
        enrol = demo[['FACPATID', 'enroldt']].copy()
        enrol['enroldt'] = pd.to_datetime(enrol['enroldt'], errors='coerce')
        enrol = enrol.dropna(subset=['enroldt']).drop_duplicates('FACPATID')

        last_enc = enc_dated.groupby('FACPATID')['encntdt'].max().reset_index()
        last_enc.columns = ['FACPATID', 'last_encounter']

        merged = enrol.merge(last_enc, on='FACPATID', how='inner')
        merged['years'] = (merged['last_encounter'] - merged['enroldt']).dt.days / 365.25
        merged = merged[merged['years'] >= 0]

        if len(merged) > 0:
            stats['mean_duration_years'] = round(float(merged['years'].mean()), 1)
            stats['std_duration_years'] = round(float(merged['years'].std()), 1)
            stats['median_duration_years'] = round(float(merged['years'].median()), 1)

            # --- Total person-years ---
            stats['total_person_years'] = round(float(merged['years'].sum()), 1)

            # --- Retention rates ---
            # Of participants enrolled ≥N years before their last possible
            # encounter date (DATA_CUTOFF), what % have an encounter after
            # the N-year mark from enrollment?
            merged_ret = merged.copy()
            merged_ret['years_since_enrollment'] = (
                (DATA_CUTOFF - merged_ret['enroldt']).dt.days / 365.25
            )
            retention = {}
            for yr in [1, 2, 3]:
                eligible = merged_ret[merged_ret['years_since_enrollment'] >= yr]
                if len(eligible) > 0:
                    retained = eligible[eligible['years'] >= yr]
                    retention[f"year_{yr}"] = {
                        "eligible": int(len(eligible)),
                        "retained": int(len(retained)),
                        "rate_pct": round(100.0 * len(retained) / len(eligible), 1),
                    }
            if retention:
                stats['retention'] = retention

            # --- Active participants (encounter in 12 months before data cutoff) ---
            cutoff_12m = DATA_CUTOFF - pd.Timedelta(days=365)
            active_12m = int((merged['last_encounter'] >= cutoff_12m).sum())
            stats['active_last_12m'] = active_12m

            # --- Observation period distribution ---
            obs_bins = [0, 0.5, 1, 2, 3, 100]
            obs_labels = ['<6 mo', '6-12 mo', '1-2 yr', '2-3 yr', '3+ yr']
            obs_cut = pd.cut(merged['years'], bins=obs_bins, labels=obs_labels,
                             include_lowest=True)
            obs_dist = obs_cut.value_counts().sort_index()
            stats['observation_period_distribution'] = [
                {"label": str(k), "count": int(v)}
                for k, v in obs_dist.items() if v > 0
            ]

            if 'dstype' in demo.columns:
                ds_map = demo[['FACPATID', 'dstype']].drop_duplicates('FACPATID')
                duration_df = merged.merge(ds_map, on='FACPATID', how='left')

    # --- By disease ---
    if 'dstype' in enc.columns:
        by_disease = {}
        for ds in sorted(enc['dstype'].dropna().unique()):
            ds_enc = enc[enc['dstype'] == ds]
            ds_per_pt = ds_enc.groupby('FACPATID').size()
            ds_stats = {
                "patients": int(ds_enc['FACPATID'].nunique()),
                "encounters": int(len(ds_enc)),
                "mean_per_patient": round(float(ds_per_pt.mean()), 1),
                "median_per_patient": int(ds_per_pt.median()),
                "std_per_patient": round(float(ds_per_pt.std()), 1),
                "patients_3plus": int((ds_per_pt >= 3).sum()),
            }

            # Duration per disease
            if duration_df is not None and 'dstype' in duration_df.columns:
                ds_dur = duration_df[duration_df['dstype'] == ds]['years']
                if len(ds_dur) > 0:
                    ds_stats['mean_duration_years'] = round(float(ds_dur.mean()), 1)
                    ds_stats['std_duration_years'] = round(float(ds_dur.std()), 1)
                    ds_stats['total_person_years'] = round(float(ds_dur.sum()), 1)

            # Inter-visit interval per disease
            if enc_dated is not None:
                ds_enc_dated = enc_dated[enc_dated['FACPATID'].isin(
                    ds_enc['FACPATID'].unique()
                )]
                ds_ivi = _compute_inter_visit_intervals(ds_enc_dated)
                if ds_ivi:
                    ds_stats['inter_visit_interval'] = ds_ivi

            # Retention per disease
            if duration_df is not None and 'dstype' in duration_df.columns:
                ds_merged = duration_df[duration_df['dstype'] == ds].copy()
                if len(ds_merged) > 0:
                    ds_merged['years_since_enrollment'] = (
                        (DATA_CUTOFF - ds_merged['enroldt']).dt.days / 365.25
                    )
                    ds_retention = {}
                    for yr in [1, 2, 3]:
                        eligible = ds_merged[ds_merged['years_since_enrollment'] >= yr]
                        if len(eligible) > 0:
                            retained = eligible[eligible['years'] >= yr]
                            ds_retention[f"year_{yr}"] = {
                                "eligible": int(len(eligible)),
                                "retained": int(len(retained)),
                                "rate_pct": round(100.0 * len(retained) / len(eligible), 1),
                            }
                    if ds_retention:
                        ds_stats['retention'] = ds_retention

            by_disease[ds] = ds_stats
        stats["by_disease"] = by_disease

    return stats


def _compute_inter_visit_intervals(enc_dated) -> dict:
    """Compute inter-visit interval statistics from dated encounters.

    Statistical approach:
    1. For each participant with ≥2 visits, sort encounters chronologically.
    2. Compute all consecutive intervals (visit[i+1] - visit[i]) in months.
    3. Take the per-participant median interval (robust to irregular spacing).
    4. Report population-level statistics on those per-participant medians:
       - Median (robust central tendency - not affected by extreme outliers)
       - Mean ± SD (for parametric comparisons)
       - IQR (Q1, Q3) for dispersion
    5. Also report total number of intervals and participants included.

    This two-level summarization (per-participant median → population median)
    prevents participants with many visits from dominating the statistic and
    handles irregular visit spacing correctly.
    """
    import numpy as np

    if enc_dated is None or enc_dated.empty:
        return {}

    # Sort by patient then date
    sorted_enc = enc_dated.sort_values(['FACPATID', 'encntdt'])

    # Compute consecutive intervals per participant
    sorted_enc = sorted_enc.copy()
    sorted_enc['prev_date'] = sorted_enc.groupby('FACPATID')['encntdt'].shift(1)
    sorted_enc['interval_days'] = (
        sorted_enc['encntdt'] - sorted_enc['prev_date']
    ).dt.days
    intervals = sorted_enc.dropna(subset=['interval_days'])
    intervals = intervals[intervals['interval_days'] > 0]

    if intervals.empty:
        return {}

    # Per-participant median interval (in months)
    pt_median_months = (
        intervals.groupby('FACPATID')['interval_days']
        .median() / 30.44  # average days per month
    )

    n_participants = len(pt_median_months)
    n_intervals = len(intervals)

    if n_participants == 0:
        return {}

    medians = pt_median_months.values
    result = {
        "n_participants": int(n_participants),
        "n_intervals": int(n_intervals),
        "median_months": round(float(np.median(medians)), 1),
        "mean_months": round(float(np.mean(medians)), 1),
        "std_months": round(float(np.std(medians, ddof=1)), 1) if n_participants > 1 else 0.0,
        "q1_months": round(float(np.percentile(medians, 25)), 1),
        "q3_months": round(float(np.percentile(medians, 75)), 1),
    }

    return result


STUDY_START_DATE = pd.Timestamp('2019-01-01')


def _harmonize_disease(base_cohort) -> dict:
    """
    Every table takes a participant's disease from the Diagnosis form. Encounters and
    Demographics carry their own dstype, and a participant can disagree between them
    (one participant, BMD in Diagnosis and ALS on both visits, KNOWN_ISSUES SCHEMA-019),
    which made per-disease totals differ by one between tables. Returns how many
    participants were changed in each table.
    """
    diag = base_cohort.get('diagnosis')
    if diag is None or 'dstype' not in diag.columns:
        return {}
    ds = diag.drop_duplicates('FACPATID').set_index('FACPATID')['dstype']
    changed = {}
    for name in ('encounters', 'demographics', 'medications'):
        df = base_cohort.get(name)
        if df is None or 'dstype' not in df.columns:
            continue
        new = df['FACPATID'].map(ds)
        diff = new.notna() & (new != df['dstype'])
        changed[name] = int(df.loc[diff, 'FACPATID'].nunique())
        df = df.copy()
        df.loc[new.notna(), 'dstype'] = new[new.notna()]
        base_cohort[name] = df
    return changed


def _merge_legacy_site_ids(base_cohort: dict) -> int:
    """Count each site once: "1441_legacy" and "1441" are the same facility.

    The extract gives five sites a second, "_legacy" facility ID (USNDR-era records).
    Left alone, a site holding participants under both IDs is counted twice in the
    facility total, the site list and the map. Strips the suffix in every table, then
    recomputes facility_info. Returns how many legacy IDs were merged.
    """
    from src.analytics.cohorts import _compute_facility_info
    merged = set()
    for key, df in base_cohort.items():
        if isinstance(df, pd.DataFrame) and 'FACILITY_DISPLAY_ID' in df.columns:
            ids = df['FACILITY_DISPLAY_ID'].astype(str)
            legacy = ids.str.endswith('_legacy')
            merged |= set(ids[legacy].unique())
            df.loc[legacy, 'FACILITY_DISPLAY_ID'] = ids[legacy].str.replace(
                '_legacy', '', regex=False)
    if 'demographics' in base_cohort:
        base_cohort['facility_info'] = _compute_facility_info(base_cohort['demographics'])
    return len(merged)


def _correct_enrollment_dates(base_cohort: dict) -> dict:
    """Fix enrollment dates that cannot be right, once, before anything uses them.

    The MOVR Data Hub Study began 2019-01-01 (earlier visits are USNDR-protocol data), so
    an earlier `enroldt` is not a MOVR Data Hub enrollment (KNOWN_ISSUES SCHEMA-017 in movr-clinical-analytics; two are year
    typos). Those, and missing dates, are set to the participant's first visit on or
    after the study start. A participant with no such visit keeps a missing date.
    Retrospective visits before enrollment are allowed and are not touched.

    Modifies base_cohort['demographics'] in place; returns counts for the metadata.
    """
    demo = base_cohort.get('demographics', pd.DataFrame())
    enc = base_cohort.get('encounters', pd.DataFrame())
    if demo.empty or 'enroldt' not in demo.columns or enc.empty:
        return {}
    enrol = pd.to_datetime(demo['enroldt'], errors='coerce', format='mixed')
    visits = pd.to_datetime(enc['encntdt'], errors='coerce', format='mixed')
    first_in_study = (enc.assign(_t=visits)
                      .loc[lambda x: x['_t'] >= STUDY_START_DATE]
                      .groupby('FACPATID')['_t'].min())
    pre = enrol < STUDY_START_DATE
    missing = enrol.isna()
    fix = pre | missing
    replacement = demo.loc[fix, 'FACPATID'].map(first_in_study)
    demo.loc[fix, 'enroldt'] = replacement.dt.strftime('%Y-%m-%d')
    return {
        "rule": ("Enrollment dates before the study start (2019-01-01) or missing are "
                 "set to the participant's first visit on or after 2019-01-01."),
        "before_study_start_corrected": int(pre.sum()),
        "missing_filled": int((missing & replacement.notna()).sum()),
        "missing_remaining": int((missing & replacement.isna()).sum()),
    }


def _compute_enrollment_timeline(base_cohort: dict) -> dict:
    """Compute monthly enrollment counts by disease and by state+disease.

    Missing enrollment dates are defaulted to the study start (2019-01-01).
    Dates before the study start are preserved but flagged.
    """
    demo = base_cohort.get('demographics', pd.DataFrame())
    if demo.empty or 'FACPATID' not in demo.columns or 'enroldt' not in demo.columns:
        return {}

    df = demo[['FACPATID', 'enroldt', 'dstype', 'FACILITY_DISPLAY_ID']].copy()
    df = df.drop_duplicates('FACPATID')

    # Parse enrollment dates
    df['enrol_date'] = pd.to_datetime(df['enroldt'], errors='coerce')

    missing_count = int(df['enrol_date'].isna().sum())
    pre_study_count = int((df['enrol_date'] < STUDY_START_DATE).sum())

    # --- Clamp pre-study enrollment dates ---
    # Use first encounter date if available and >= study start, else study start
    enc = base_cohort.get('encounters', pd.DataFrame())
    first_enc_map = {}
    if not enc.empty and 'FACPATID' in enc.columns and 'encntdt' in enc.columns:
        enc_dates = enc[['FACPATID', 'encntdt']].copy()
        enc_dates['encntdt'] = pd.to_datetime(enc_dates['encntdt'], errors='coerce')
        first_enc = enc_dates.dropna(subset=['encntdt']).groupby('FACPATID')['encntdt'].min()
        first_enc_map = first_enc.to_dict()

    pre_study_mask = df['enrol_date'] < STUDY_START_DATE
    for idx in df.index[pre_study_mask]:
        facpatid = df.at[idx, 'FACPATID']
        first = first_enc_map.get(facpatid)
        if first is not None and first >= STUDY_START_DATE:
            df.at[idx, 'enrol_date'] = first
        else:
            df.at[idx, 'enrol_date'] = STUDY_START_DATE

    clamped_count = int(pre_study_mask.sum())

    # Default missing dates to first encounter or study start
    missing_mask = df['enrol_date'].isna()
    for idx in df.index[missing_mask]:
        facpatid = df.at[idx, 'FACPATID']
        first = first_enc_map.get(facpatid)
        if first is not None and first >= STUDY_START_DATE:
            df.at[idx, 'enrol_date'] = first
        else:
            df.at[idx, 'enrol_date'] = STUDY_START_DATE

    # Public release: enrollment by disease and calendar quarter only. The earlier
    # state x disease x month table published mostly single participants (1,430 of
    # 1,464 rows were under 11), so state is not published and quarters are merged
    # until every bin holds at least 11 (utils/suppression.merge_small_periods).
    df['quarter'] = df['enrol_date'].dt.to_period('Q')
    q_all = pd.period_range(df['quarter'].min(), df['quarter'].max(), freq='Q')

    def _bins(sub):
        vc = sub['quarter'].value_counts()
        series = [(q, q, int(vc.get(q, 0))) for q in q_all]
        out = []
        for start, end, n in merge_small_periods(series):
            label = f"{start.year} Q{start.quarter}" if start == end else \
                f"{start.year} Q{start.quarter} to {end.year} Q{end.quarter}"
            out.append({
                "period": label,
                "start": start.start_time.strftime('%Y-%m-%d'),
                "end": end.end_time.strftime('%Y-%m-%d'),
                "count": n,
            })
        return out

    by_disease_quarter = []
    for disease, sub in df.groupby('dstype'):
        for b in _bins(sub):
            by_disease_quarter.append({"disease": disease, **b})

    return {
        "by_disease_quarter": by_disease_quarter,
        "all_diseases_by_quarter": _bins(df),
        "granularity_note": ("Enrollment is published by disease and calendar quarter. "
                             "Quarters are combined where fewer than 11 participants "
                             "enrolled. State-level enrollment is not published."),
        "total_patients": int(len(df)),
    }


def _previous_site_coords() -> dict:
    """Read facility coordinates out of the currently committed snapshot.

    Returns ``{facility_id: (lat, lon)}`` for every site that already has
    both values, or an empty dict if there is no usable snapshot.
    """
    snapshot_path = Path(__file__).parent.parent / 'stats' / 'database_snapshot.json'
    if not snapshot_path.exists():
        return {}
    try:
        with open(snapshot_path) as f:
            previous = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}
    coords = {}
    for loc in previous.get('facilities', {}).get('site_locations', []) or []:
        lat, lon = loc.get('lat'), loc.get('lon')
        if lat is not None and lon is not None:
            coords[str(loc.get('facility_id'))] = (lat, lon)
    return coords


def _load_site_reference():
    """movr_sites.csv as a frame with the tracker's column names, or None."""
    import os, socket
    path = os.environ.get("MOVR_SITE_REFERENCE")
    if not path:
        cfg = Path(__file__).resolve().parents[2] / "movr-clinical-analytics" / "config" / "host_paths.yaml"
        if cfg.exists():
            import yaml
            path = (yaml.safe_load(cfg.read_text()) or {}).get("SiteReference", {}).get(socket.gethostname())
    if not path or not Path(path).exists():
        print("   movr_sites.csv not found - using the tracker Excel")
        return None
    r = pd.read_csv(path, dtype=str)
    r = r[r['is_legacy_id'].fillna('').str.lower().isin(['', 'false', '0', 'no'])]
    guess = r['needs_review'].fillna('').str.contains('educated guess')
    print(f"   Site reference: {path.split('/')[-1]}, {len(r)} sites, "
          f"{int(guess.sum())} with an unconfirmed location")
    return pd.DataFrame({
        'FACILITY_DISPLAY_ID': r['facility_display_id'], 'City': r['city'],
        'State': r['state'], 'Zip': r['zip'], 'Region': r['region'],
        'Site Type': r['site_type'], '_guess': guess,
    })


def _build_site_geography(base_cohort: dict) -> list:
    """Build site locations from actual encounter data + metadata for geography.

    Patient counts and per-disease breakdowns come from the data itself
    (encounters grouped by FACILITY_DISPLAY_ID × dstype).  Location metadata
    (city, state, ZIP → lat/lon) comes from the MOVR Sites tracker Excel.
    Sites that appear in the data but not the metadata are included with
    null coordinates.  No facility names are stored.
    """
    enc = base_cohort['encounters']
    if enc.empty or 'FACILITY_DISPLAY_ID' not in enc.columns:
        return []

    # One site per participant, the site of their counted enrollment, as in the site
    # total. Visits from a linked USNDR enrollment or a second enrollment can sit at
    # another site, and counting those would add sites with no participants of their own.
    demo = base_cohort.get('demographics')
    if demo is not None and 'FACILITY_DISPLAY_ID' in demo.columns:
        home = demo.drop_duplicates('FACPATID').set_index('FACPATID')['FACILITY_DISPLAY_ID'].astype(str)
        enc = enc[enc['FACILITY_DISPLAY_ID'].astype(str).values == enc['FACPATID'].map(home).values]

    # --- Source of truth: patient counts from data ---
    fac_total = (
        enc.groupby('FACILITY_DISPLAY_ID')['FACPATID']
        .nunique()
        .reset_index()
        .rename(columns={'FACPATID': 'patient_count'})
    )
    fac_total['facility_id'] = fac_total['FACILITY_DISPLAY_ID'].astype(str)

    # Per-disease counts per facility
    disease_counts = {}
    if 'dstype' in enc.columns:
        fac_ds = (
            enc.groupby(['FACILITY_DISPLAY_ID', 'dstype'])['FACPATID']
            .nunique()
            .reset_index()
            .rename(columns={'FACPATID': 'patients'})
        )
        for _, row in fac_ds.iterrows():
            fid = str(row['FACILITY_DISPLAY_ID'])
            ds = str(row['dstype'])
            disease_counts.setdefault(fid, {})[ds] = int(row['patients'])

    all_diseases = sorted(enc['dstype'].dropna().unique()) if 'dstype' in enc.columns else []

    # --- Location metadata ---
    # Preferred: the team site reference, movr_sites.csv in OneDrive (MOVR 1.0
    # (Legacy)/DDR Operations), found through MOVR_SITE_REFERENCE or the sibling
    # movr-clinical-analytics repo's config. Fallback: the older tracker Excel.
    # Sites whose location the reference marks as an educated guess are mapped too
    # (decision of the MOVR leads, 2026-12-02) and counted as unconfirmed.
    excel_path = Path(__file__).parent.parent / 'data' / 'MOVR Sites - Tracker Information - EK.xlsx'
    sites_meta = _load_site_reference()
    meta_lookup = {}
    if sites_meta is None and excel_path.exists():
        sites_meta = pd.read_excel(excel_path)
    if sites_meta is not None:
        try:
            import pgeocode
            nomi = pgeocode.Nominatim('us')
        except ImportError:
            nomi = None

        # pgeocode is an optional dependency and needs network access on first
        # use. Without it, fall back to the coordinates already in the
        # committed snapshot so re-running this script never silently
        # un-maps the sites.
        previous_coords = _previous_site_coords()
        if nomi is None:
            if previous_coords:
                print(f"   pgeocode unavailable - reusing {len(previous_coords)} "
                      f"coordinates from the existing snapshot")
            else:
                print("⚠️  pgeocode not installed and no previous snapshot "
                      "coordinates - site map will be empty")

        for _, mrow in sites_meta.iterrows():
            mid = str(mrow['FACILITY_DISPLAY_ID']).replace('.0', '')
            if not str(mrow.get('Zip', '')).strip() or str(mrow.get('Zip')) == 'nan':
                continue
            zipcode = str(mrow['Zip']).split('.')[0].split('-')[0].zfill(5)

            lat, lon = None, None
            if nomi is not None:
                geo = nomi.query_postal_code(zipcode)
                lat = float(geo.latitude) if pd.notna(geo.latitude) else None
                lon = float(geo.longitude) if pd.notna(geo.longitude) else None
            if lat is None or lon is None:
                lat, lon = previous_coords.get(mid, (lat, lon))

            state = str(mrow['State']).strip()
            meta_lookup[mid] = {
                "city": str(mrow['City']).strip(),
                "state": state,
                "region": str(mrow.get('Region', '')).strip(),
                "site_type": str(mrow.get('Site Type', '')).strip(),
                "lat": lat,
                "lon": lon,
                "continental": state not in ('HI', 'AK', 'PR', 'GU', 'VI', 'AS', 'MP'),
            }
    else:
        print("⚠️  Site tracker Excel not found - locations unavailable")

    # --- Merge data counts with metadata ---
    locations = []
    for _, row in fac_total.iterrows():
        fid = row['facility_id']
        meta = meta_lookup.get(fid, {})
        ds_counts = disease_counts.get(fid, {})

        locations.append({
            "facility_id": fid,
            "city": meta.get("city", ""),
            "state": meta.get("state", ""),
            "region": meta.get("region", ""),
            "site_type": meta.get("site_type", ""),
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
            "continental": meta.get("continental", True),
            "patient_count": int(row['patient_count']),
            "by_disease": ds_counts,
        })

    locations.sort(key=lambda x: x['patient_count'], reverse=True)

    mapped = sum(1 for loc in locations if loc['lat'] is not None)
    in_data_only = sum(1 for loc in locations if not meta_lookup.get(loc['facility_id']))
    print(f"📍 Site geography: {len(locations)} sites from data, "
          f"{mapped} geocoded, {in_data_only} data-only (no metadata)")
    if all_diseases:
        print(f"   Disease types: {', '.join(all_diseases)}")
    return locations


def _compute_clinical_availability(base_cohort: dict) -> dict:
    """Compute clinical domain data availability (patients with data)."""
    enc = base_cohort['encounters']
    if enc.empty or 'FACPATID' not in enc.columns:
        return {}

    patient_ids = set(base_cohort['patient_ids'])

    def _patients_with(col):
        if col not in enc.columns:
            return 0
        has = enc[col].notna() & (enc[col].astype(str).str.strip() != '')
        return int(enc.loc[has, 'FACPATID'].nunique())

    def _data_points(col):
        if col not in enc.columns:
            return 0
        has = enc[col].notna() & (enc[col].astype(str).str.strip() != '')
        return int(has.sum())

    def _patients_multi(col):
        if col not in enc.columns:
            return 0
        has = enc[col].notna() & (enc[col].astype(str).str.strip() != '')
        pt_counts = enc.loc[has].groupby('FACPATID').size()
        return int((pt_counts > 1).sum())

    # Load additional parquet tables and filter to cohort patients
    data_dir = Path(__file__).parent.parent / 'data'

    def _load_filtered(filename):
        path = data_dir / filename
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_parquet(path)
        if 'FACPATID' in df.columns:
            df = df[df['FACPATID'].isin(patient_ids)]
        return df

    enc_meds = _load_filtered('encounter_medication_rg.parquet')
    log_meds = _load_filtered('log_medication_rg.parquet')
    enc_devices = _load_filtered('encounter_assistivedevice_rg.parquet')
    log_devices = _load_filtered('log_assistivedevice_rg.parquet')
    enc_hosp = _load_filtered('encounter_hospitalization_rg.parquet')
    log_hosp = _load_filtered('log_hospitalization_rg.parquet')
    log_surgery = _load_filtered('log_surgery_rg.parquet')
    spin_maint = _load_filtered('encounter_spinrazamaintenancedose_rg.parquet')
    enc_pulm_dev = _load_filtered('encounter_pulmonarydevice_rg.parquet')
    log_pulm_dev = _load_filtered('log_pulmonarydevice_rg.parquet')

    # --- Medication drug class breakdown ---
    med_stats = _compute_medication_stats(enc, enc_meds, log_meds)

    # --- Spinraza eCRF ---
    spin_cols = [c for c in enc.columns if any(
        kw in c.lower() for kw in ['spin', 'spiclin', 'sptrt', 'splst']
    ) and c.lower() not in ('respinsf', 'spincurv', 'stdsplst', 'wlksplst')]
    spin_maint_cols = [c for c in spin_maint.columns if c not in (
        'CASE_ID', 'PATIENT_DISPLAY_ID', 'MASTER_PATIENT_ID',
        'SCHEDULED_FORM_NAME', 'FORM_VERSION', 'FACILITY_DISPLAY_ID',
        'FACILITY_NAME', 'CREATED_DT', 'MODIFIED_DT', 'FORM_STATUS',
        'CREATED_BY', 'UPDATED_BY', 'UPLOADED_BY', 'Access Case', 'FACPATID'
    )]
    spinraza_stats = {
        "ecrf_fields": len(spin_cols) + len(spin_maint_cols),
        "maintenance_records": len(spin_maint),
        "patients_with_maintenance": int(spin_maint['FACPATID'].nunique()) if not spin_maint.empty else 0,
        "patients_eap": _patients_with('spiclin'),
    }

    # --- Devices (encounter + log combined) ---
    dev_enc_pts = set(enc_devices['FACPATID'].dropna()) if not enc_devices.empty else set()
    dev_log_pts = set(log_devices['FACPATID'].dropna()) if not log_devices.empty else set()
    pulm_enc_pts = set(enc_pulm_dev['FACPATID'].dropna()) if not enc_pulm_dev.empty else set()
    pulm_log_pts = set(log_pulm_dev['FACPATID'].dropna()) if not log_pulm_dev.empty else set()

    devices_stats = {
        "assistive_patients": len(dev_enc_pts | dev_log_pts),
        "assistive_records": len(enc_devices) + len(log_devices),
        "pulmonary_patients": len(pulm_enc_pts | pulm_log_pts),
        "pulmonary_records": len(enc_pulm_dev) + len(log_pulm_dev),
    }

    # --- Hospitalizations (encounter + log combined) ---
    hosp_enc_pts = set(enc_hosp['FACPATID'].dropna()) if not enc_hosp.empty else set()
    hosp_log_pts = set(log_hosp['FACPATID'].dropna()) if not log_hosp.empty else set()
    hosp_stats = {
        "patients": len(hosp_enc_pts | hosp_log_pts),
        "records": len(enc_hosp) + len(log_hosp),
    }
    # Top reasons from encounter table
    if not enc_hosp.empty and 'hsprsn' in enc_hosp.columns:
        reasons = enc_hosp['hsprsn'].dropna()
        reasons = reasons[reasons.astype(str).str.strip() != '']
        hosp_stats["top_reasons"] = {
            str(k): int(v) for k, v in reasons.value_counts().head(8).items()
        }

    # --- Surgeries (log) ---
    surg_stats = {"patients": 0, "records": 0}
    if not log_surgery.empty:
        surg_stats["patients"] = int(log_surgery['FACPATID'].nunique())
        surg_stats["records"] = len(log_surgery)
        if 'srgtype' in log_surgery.columns:
            stypes = log_surgery['srgtype'].dropna()
            stypes = stypes[stypes.astype(str).str.strip() != '']
            surg_stats["types"] = {
                str(k): int(v) for k, v in stypes.value_counts().items()
                if str(k).strip()
            }

    return {
        "functional_scores": {
            "alsfrs_r": {"patients": _patients_with('alsfrstl'), "data_points": _data_points('alsfrstl'), "patients_longitudinal": _patients_multi('alsfrstl'), "label": "ALSFRS-R"},
            "hfmse": {"patients": _patients_with('hfmsesc'), "data_points": _data_points('hfmsesc'), "patients_longitudinal": _patients_multi('hfmsesc'), "label": "HFMSE"},
            "chop_intend": {"patients": _patients_with('cittlscr'), "data_points": _data_points('cittlscr'), "patients_longitudinal": _patients_multi('cittlscr'), "label": "CHOP-INTEND"},
            "rulm": {"patients": _patients_with('rulmcs'), "data_points": _data_points('rulmcs'), "patients_longitudinal": _patients_multi('rulmcs'), "label": "RULM"},
        },
        "timed_tests": {
            "walk_run_10m": {"patients": _patients_with('ttwr10m'), "data_points": _data_points('ttwr10m')},
            "stair_climb": {"patients": _patients_with('ttcstr'), "data_points": _data_points('ttcstr')},
            "rise_from_supine": {"patients": _patients_with('ttrsupn'), "data_points": _data_points('ttrsupn')},
        },
        "pulmonary": {
            "pft_performed": _patients_with('pftest'),
            "fvc": _patients_with('fvcrslt'),
            "fev1": _patients_with('fev1rslt'),
        },
        "cardiac": {
            "ecg": _patients_with('ecgrslt'),
            "echo": _patients_with('echorslt'),
            "cardiomyopathy": _patients_with('crdmyo'),
        },
        "medications": med_stats,
        "spinraza": spinraza_stats,
        "mobility": {
            "ambulatory_status": _patients_with('curramb'),
            "wheelchair": _patients_with('whlchr'),
            "assistive_device": _patients_with('asstdvc'),
            "falls": _patients_with('apprxfall'),
        },
        "devices": devices_stats,
        "vital_signs": {
            "height": _patients_with('height'),
            "weight": _patients_with('wgt'),
            "bmi": _patients_with('bmi'),
        },
        "nutrition": {
            "nutritional_supplementation": _patients_with('nutrthrp'),
            "feeding_method": _patients_with('feedmthd'),
            "feeding_tube": _patients_with('feedtube'),
        },
        "orthopedic": {
            "scoliosis": _patients_with('scliosis'),
            "spinal_xray": _patients_with('xrybtwvt'),
        },
        "hospitalizations": hosp_stats,
        "surgeries": surg_stats,
        "clinical_trials": _compute_trial_stats(enc),
        "care": {
            "multidisciplinary_plan": _patients_with('mltcrpl'),
            "specialists_seen": _patients_with('ptsn'),
            "specialists_referred": _patients_with('rfrto'),
        },
    }


def _compute_trial_stats(enc):
    """Compute clinical trial participation from clntrlyn encounter field."""
    if 'clntrlyn' not in enc.columns:
        return {}
    vals = enc['clntrlyn'].dropna()
    vals = vals[vals.astype(str).str.strip() != '']
    patients = int(enc.loc[vals.index, 'FACPATID'].nunique())
    breakdown = {str(k): int(v) for k, v in vals.value_counts().items()}
    # Count unique patients per category
    patient_breakdown = {}
    for cat in vals.unique():
        mask = enc['clntrlyn'] == cat
        patient_breakdown[str(cat)] = int(enc.loc[mask, 'FACPATID'].nunique())
    return {
        "patients": patients,
        "data_points": len(vals),
        "breakdown": breakdown,
        "patient_breakdown": patient_breakdown,
    }


def _compute_medication_stats(enc, enc_meds, log_meds):
    """Compute medication stats from combo_drugs (preferred) + repeat group tables."""
    import yaml

    # Combine encounter + log medication tables (for overall totals)
    all_meds = pd.concat([enc_meds, log_meds], ignore_index=True) if not log_meds.empty else enc_meds
    total_pts = int(all_meds['FACPATID'].nunique()) if not all_meds.empty and 'FACPATID' in all_meds.columns else 0

    # --- Load combo_drugs (preferred source per gene therapy config) ---
    data_dir = Path(__file__).parent.parent / 'data'
    combo_path = data_dir / 'combo_drugs.parquet'
    patient_ids = set(enc['FACPATID'].dropna().unique()) if 'FACPATID' in enc.columns else set()

    combo = pd.DataFrame()
    if combo_path.exists():
        combo = pd.read_parquet(combo_path)
        if 'FACPATID' in combo.columns:
            combo = combo[combo['FACPATID'].isin(patient_ids)]
        print(f"   combo_drugs: {len(combo):,} records, {combo['FACPATID'].nunique():,} cohort patients")

    # --- Load gene therapy config ---
    config_path = data_dir.parent / 'config' / 'gene_therapy_config.yaml'
    gt_config = {}
    if config_path.exists():
        with open(config_path) as f:
            gt_config = yaml.safe_load(f)

    # --- Gene therapy by disease from combo_drugs ---
    # Merge brand + generic names into deduplicated treatment families
    # so patients aren't double-counted (Spinraza = nusinersen, etc.)
    _TREATMENT_FAMILIES = {
        'SMA': [
            {'label': 'Spinraza (nusinersen)', 'category': 'Antisense',
             'search': ['Spinraza', 'nusinersen']},
            {'label': 'Zolgensma (onasemnogene)', 'category': 'Gene Therapy',
             'search': ['Zolgensma', 'onasemnogene']},
            {'label': 'Evrysdi (risdiplam)', 'category': 'SMN2 Modifier',
             'search': ['Evrysdi', 'risdiplam']},
        ],
        'DMD': [
            {'label': 'Exondys 51 (eteplirsen)', 'category': 'Exon Skipping',
             'search': ['Exondys', 'eteplirsen']},
            {'label': 'Vyondys 53 (golodirsen)', 'category': 'Exon Skipping',
             'search': ['Vyondys', 'golodirsen']},
            {'label': 'Amondys 45 (casimersen)', 'category': 'Exon Skipping',
             'search': ['Amondys', 'casimersen']},
            {'label': 'Viltepso (viltolarsen)', 'category': 'Exon Skipping',
             'search': ['Viltepso', 'viltolarsen']},
        ],
        'ALS': [
            {'label': 'Qalsody (tofersen)', 'category': 'Antisense',
             'search': ['Qalsody', 'tofersen']},
        ],
        'Pompe': [
            {'label': 'Lumizyme (alglucosidase alfa)', 'category': 'ERT',
             'search': ['Lumizyme', 'alglucosidase alfa']},
            {'label': 'Nexviazyme (avalglucosidase alfa)', 'category': 'ERT',
             'search': ['Nexviazyme', 'avalglucosidase alfa']},
        ],
    }

    gene_therapy_by_disease = {}
    if not combo.empty:
        for disease, families in _TREATMENT_FAMILIES.items():
            disease_patient_ids = set()
            treatments = []

            for fam in families:
                fam_pts = set()
                fam_recs = 0
                for term in fam['search']:
                    mask = combo['StandardName'].str.contains(
                        term, case=False, na=False
                    )
                    recs = int(mask.sum())
                    if recs > 0:
                        fam_pts |= set(combo.loc[mask, 'FACPATID'].dropna())
                        fam_recs += recs

                if fam_pts:
                    treatments.append({
                        "label": fam['label'],
                        "category": fam['category'],
                        "patients": len(fam_pts),
                        "records": fam_recs,
                    })
                    disease_patient_ids |= fam_pts

            if treatments:
                gene_therapy_by_disease[disease] = {
                    "total_patients": len(disease_patient_ids),
                    "treatments": treatments,
                }

        if gene_therapy_by_disease:
            parts = [f"{d}={v['total_patients']} pts" for d, v in gene_therapy_by_disease.items()]
            print(f"   Gene therapy by disease: {', '.join(parts)}")

    # --- Top medications from combo_drugs ---
    top_medications = []
    if not combo.empty and 'StandardName' in combo.columns:
        top = (
            combo.groupby('StandardName')['FACPATID']
            .nunique()
            .sort_values(ascending=False)
            .head(25)
        )
        for name, pts in top.items():
            recs = int((combo['StandardName'] == name).sum())
            top_medications.append({
                "name": str(name),
                "patients": int(pts),
                "records": recs,
            })

    # --- Drug class stats from combo_drugs (or fallback to enc/log meds) ---
    def _class_stats_combo(keywords, label):
        """Match drug classes in combo_drugs by keyword search on StandardName."""
        if combo.empty:
            return {"patients": 0, "records": 0, "label": label, "drugs": {}}

        all_pts = set()
        all_recs = 0
        drugs = {}
        for kw in keywords:
            mask = combo['StandardName'].str.contains(kw, case=False, na=False)
            recs = int(mask.sum())
            if recs > 0:
                pts = set(combo.loc[mask, 'FACPATID'].dropna())
                drugs[kw] = {"patients": len(pts), "records": recs}
                all_pts |= pts
                all_recs += recs
        return {"patients": len(all_pts), "records": all_recs, "label": label, "drugs": drugs}

    # Glucocorticoid encounter field (glcouse) breakdown
    glc_enc = {}
    if 'glcouse' in enc.columns:
        glc_vals = enc['glcouse'].dropna()
        glc_vals = glc_vals[glc_vals.astype(str).str.strip() != '']
        glc_enc["data_points"] = len(glc_vals)
        glc_enc["patients"] = int(enc.loc[glc_vals.index, 'FACPATID'].nunique())
        glc_enc["values"] = {
            str(k): int(v) for k, v in glc_vals.value_counts().items()
        }

    combo_stats = {
        "total_records": len(combo) if not combo.empty else len(all_meds),
        "total_patients": int(combo['FACPATID'].nunique()) if not combo.empty else total_pts,
        "source": "combo_drugs" if not combo.empty else "encounter_log_meds",
        "gene_therapy_by_disease": gene_therapy_by_disease,
        "top_medications": top_medications,
        "glucocorticoid_encounter": glc_enc,
        "disease_modifying_als": _class_stats_combo(
            ['riluzole', 'Radicava', 'edaravone', 'Relyvrio'],
            "Disease-Modifying (ALS)"
        ),
        "cardiac_meds": _class_stats_combo(
            ['lisinopril', 'losartan', 'enalapril', 'carvedilol', 'metoprolol',
             'spironolactone', 'digoxin', 'benazepril', 'ramipril'],
            "Cardiac Medications"
        ),
        "psych_neuro": _class_stats_combo(
            ['olanzapine', 'Nuedexta', 'gabapentin', 'sertraline',
             'lorazepam', 'amitriptyline', 'baclofen'],
            "Psych / Neuro"
        ),
        "respiratory_meds": _class_stats_combo(
            ['albuterol', 'budesonide'],
            "Respiratory"
        ),
    }

    return combo_stats


def save_snapshot(snapshot: dict, output_path: Path):
    """Save snapshot to JSON file with pretty formatting."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(enforce_min_cell(json.loads(json.dumps(snapshot, default=str))), f, indent=2)

    print(f"\n✅ Snapshot saved to: {output_path}")

    # Also create a timestamped backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = output_path.parent / f"{output_path.stem}_{timestamp}.json"
    with open(backup_path, 'w') as f:
        json.dump(enforce_min_cell(json.loads(json.dumps(snapshot, default=str))), f, indent=2)

    print(f"📁 Backup saved to: {backup_path}")


def print_summary(snapshot: dict):
    """Print human-readable summary of the snapshot."""

    print("\n" + "="*70)
    print("DATABASE STATISTICS SNAPSHOT SUMMARY")
    print("="*70)

    print(f"\n📅 Generated: {snapshot['metadata']['generated_timestamp']}")
    print(f"📊 Cohort Type: {snapshot['metadata']['cohort_type']}")

    print(f"\n👥 ENROLLMENT")
    print(f"   Total Patients: {snapshot['enrollment']['total_patients']:,}")

    print(f"\n🧬 DISEASE DISTRIBUTION")
    for disease, stats in sorted(
        snapshot['disease_distribution']['disease_summary'].items(),
        key=lambda x: x[1]['count'],
        reverse=True
    ):
        print(f"   {disease}: {stats['count']:,} patients ({stats['percentage']:.1f}%)")

    print(f"\n🏥 FACILITIES")
    print(f"   Total Facilities: {snapshot['facilities']['total_facilities']}")
    print(f"   Top 5 Sites (by patient count):")
    for facility in snapshot['facilities']['all_facilities'][:5]:
        print(f"      Site {facility['FACILITY_DISPLAY_ID']}: {facility['patient_count']:,} patients")

    print(f"\n📋 DATA AVAILABILITY")
    print(f"   Demographics: {snapshot['data_availability']['demographics_records']:,} records")
    print(f"   Diagnosis: {snapshot['data_availability']['diagnosis_records']:,} records")
    print(f"   Encounters: {snapshot['data_availability']['encounter_records']:,} records")
    print(f"   Medications: {snapshot['data_availability']['medication_records']:,} records")

    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description="Generate database statistics snapshot")
    parser.add_argument("--output", "-o",
                       default="stats/database_snapshot.json",
                       help="Output file path (default: stats/database_snapshot.json)")
    parser.add_argument("--include-usndr", action="store_true",
                       help="Include USNDR-only participants in counts")
    parser.add_argument("--quiet", "-q", action="store_true",
                       help="Suppress summary output")

    args = parser.parse_args()

    try:
        # Generate snapshot
        snapshot = generate_snapshot(include_usndr=args.include_usndr)

        # Save to file
        output_path = Path(args.output)
        save_snapshot(snapshot, output_path)

        # Print summary unless quiet mode
        if not args.quiet:
            print_summary(snapshot)

        print("\n✅ Snapshot generation complete!")
        print(f"\n💡 TIP: Claude Code can now instantly answer questions like:")
        print("   - 'How many DMD patients do we have?'")
        print("   - 'What's the total enrollment count?'")
        print("   - 'Show me the facility distribution'")
        print(f"\n   Just ask, and I'll read: {output_path}")

        return 0

    except Exception as e:
        print(f"\n❌ Error generating snapshot: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

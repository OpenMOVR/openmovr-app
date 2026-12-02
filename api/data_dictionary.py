"""
Data Dictionary API Layer

Provides a facade over the core data dictionary module for web display.
Supports curated snapshot (stats/curated_dictionary.json) with fallback
to raw parquet (data/datadictionary.parquet).
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd

# Add parent directory to path to import from src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_processing.data_dictionary import DataDictionary

CURATED_SNAPSHOT_PATH = Path(__file__).parent.parent / "stats" / "curated_dictionary.json"
# Produced in movr-clinical-analytics (scripts/openmovr/generate_field_coverage.py)
# and copied here by scripts/openmovr/export_to_app.py.
FIELD_COVERAGE_PATH = Path(__file__).parent.parent / "stats" / "field_coverage.json"

# Coverage statuses that mean "this disease's participants have data in this field".
_HAS_DATA = {"ok", "data_not_on_form"}


# Known mislabeled fields - marked for wrong disease in data dictionary
MISLABELED_FIELDS = {
    'LGMD': [
        # FSHD fields incorrectly marked as LGMD
        'fshdcsfw', 'fshdcssgi', 'fshdcsuli', 'fshdcsli',
        'fshdcspgi', 'fshdcsami', 'fshdtcs',
    ],
    # Add other disease mislabelings as discovered
}

# Disease prefixes - fields starting with these belong to that disease
DISEASE_PREFIXES = {
    'ALS': ['als'],
    'BMD': ['bmd'],
    'DMD': ['dmd'],
    'SMA': ['sma'],
    'LGMD': ['lg'],
    'FSHD': ['fshd'],
    'Pompe': ['pom', 'gaa', 'ert'],
}


class DataDictionaryAPI:
    """
    API for data dictionary operations in the webapp.

    Provides clean interface for searching, filtering, and displaying
    field metadata from the MOVR data dictionary.
    """

    _instance: Optional["DataDictionaryAPI"] = None
    _dd: Optional[DataDictionary] = None
    _curated_snapshot: Optional[dict] = None
    _curated_df: Optional[pd.DataFrame] = None
    _data_source: str = "unknown"

    @classmethod
    def _get_dd(cls) -> DataDictionary:
        """Get cached DataDictionary instance."""
        if cls._dd is None:
            cls._dd = DataDictionary()
            cls._dd.load_parquet()
        return cls._dd

    @classmethod
    def _load_curated_snapshot(cls) -> Optional[dict]:
        """Load curated dictionary snapshot if available."""
        if cls._curated_snapshot is not None:
            return cls._curated_snapshot
        if CURATED_SNAPSHOT_PATH.exists():
            with open(CURATED_SNAPSHOT_PATH) as f:
                cls._curated_snapshot = json.load(f)
            return cls._curated_snapshot
        return None

    @classmethod
    def _get_curated_df(cls) -> Optional[pd.DataFrame]:
        """Build a DataFrame from the curated snapshot."""
        if cls._curated_df is not None:
            return cls._curated_df
        snapshot = cls._load_curated_snapshot()
        if not snapshot:
            return None
        fields = snapshot.get("fields", [])
        if not fields:
            return None
        df = pd.DataFrame(fields)
        # Rename to match raw parquet column names for compatibility
        col_map = {
            "field_name": "Field Name",
            "description": "Description",
            "display_label": "Display Label",
            "file_form": "File/Form",
            "excel_tab": "Excel Tab",
            "clinical_domain": "Clinical Domain",
            "field_type": "Field Type",
            "numeric_ranges": "Numeric Ranges",
            "is_required": "Required",
        }
        df.rename(columns=col_map, inplace=True)
        # Convert disease booleans to "Yes"/""
        disease_cols = ["ALS", "BMD", "DMD", "SMA", "LGMD", "FSHD", "Pompe"]
        for col_lower in [d.lower() for d in disease_cols]:
            col_upper = [d for d in disease_cols if d.lower() == col_lower]
            if col_upper and col_lower in df.columns:
                df[col_upper[0]] = df[col_lower].apply(lambda x: "Yes" if x else "")
                if col_lower != col_upper[0]:
                    df.drop(columns=[col_lower], inplace=True)
        cls._curated_df = df
        return cls._curated_df

    @classmethod
    def get_data_source(cls) -> str:
        """Return whether using curated snapshot or raw parquet."""
        cls.load_dictionary()  # ensure source is resolved
        return cls._data_source

    @classmethod
    def load_dictionary(cls) -> pd.DataFrame:
        """
        Load the data dictionary as a DataFrame.
        Tries curated snapshot first, falls back to raw parquet.

        Returns:
            DataFrame with all fields and metadata
        """
        curated = cls._get_curated_df()
        if curated is not None:
            cls._data_source = "curated_snapshot"
            return curated.copy()
        cls._data_source = "raw_parquet"
        return cls._get_dd()._data.copy()

    @classmethod
    def get_clinical_domains(cls) -> List[str]:
        """Return list of clinical domains from curated snapshot."""
        snapshot = cls._load_curated_snapshot()
        if snapshot:
            return snapshot.get("canonical_domains", [])
        return []

    @classmethod
    def get_domain_summary(cls) -> List[dict]:
        """Return domain × disease summary from curated snapshot."""
        snapshot = cls._load_curated_snapshot()
        if snapshot:
            return snapshot.get("domain_summary", [])
        return []

    @classmethod
    def get_curated_metadata(cls) -> dict:
        """Return metadata from curated snapshot."""
        snapshot = cls._load_curated_snapshot()
        if snapshot:
            return snapshot.get("metadata", {})
        return {}

    @classmethod
    def get_forms(cls) -> List[str]:
        """
        Get list of unique forms (File/Form column) in the dictionary.

        Returns:
            Sorted list of form names
        """
        df = cls.load_dictionary()
        if "File/Form" in df.columns:
            forms = df["File/Form"].dropna().unique().tolist()
            return sorted(forms)
        return []

    @classmethod
    def get_excel_tabs(cls) -> List[str]:
        """
        Get list of unique Excel tabs/sheets in the dictionary.

        Returns:
            Sorted list of Excel tab names
        """
        df = cls.load_dictionary()
        if "Excel Tab" in df.columns:
            tabs = df["Excel Tab"].dropna().unique().tolist()
            return sorted(tabs)
        return []

    @classmethod
    def get_field_types(cls) -> List[str]:
        """
        Get list of unique field types in the dictionary.

        Returns:
            Sorted list of field types
        """
        df = cls.load_dictionary()
        if "Field Type" in df.columns:
            types = df["Field Type"].dropna().unique().tolist()
            return sorted(types)
        return []

    @classmethod
    def get_diseases(cls) -> List[str]:
        """
        Get list of diseases with columns in the dictionary.

        Returns:
            List of disease codes
        """
        # Known disease columns in the data dictionary
        disease_cols = ["ALS", "BMD", "DMD", "SMA", "LGMD", "FSHD", "Pompe"]
        df = cls.load_dictionary()
        return [d for d in disease_cols if d in df.columns]

    @classmethod
    def search_fields(
        cls,
        search_text: str = "",
        form_filter: Optional[str] = None,
        excel_tab_filter: Optional[str] = None,
        disease_filter: Optional[str] = None,
        field_type_filter: Optional[str] = None,
        clinical_domain_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Search and filter the data dictionary.

        Args:
            search_text: Text to search in field name, description, label
            form_filter: Filter by File/Form name (Demographics, Diagnosis, etc.)
            excel_tab_filter: Filter by Excel Tab/Sheet name
            disease_filter: Filter by disease applicability
            field_type_filter: Filter by field type

        Returns:
            Filtered DataFrame
        """
        df = cls.load_dictionary()

        # Apply text search
        if search_text and search_text.strip():
            search_lower = search_text.lower()
            search_cols = ["Field Name", "Description", "Display Label"]

            mask = pd.Series(False, index=df.index)
            for col in search_cols:
                if col in df.columns:
                    mask |= df[col].astype(str).str.lower().str.contains(
                        search_lower, na=False
                    )
            df = df[mask]

        # Apply form filter (File/Form column)
        if form_filter and form_filter != "All":
            if "File/Form" in df.columns:
                df = df[df["File/Form"] == form_filter]

        # Apply Excel Tab filter
        if excel_tab_filter and excel_tab_filter != "All":
            if "Excel Tab" in df.columns:
                df = df[df["Excel Tab"] == excel_tab_filter]

        # Apply disease filter. A field belongs to a disease if the dictionary
        # marks it for that disease OR that disease's participants have data in
        # it. The dictionary flags alone miss fields such as curramb (current
        # ambulatory status), marked for Pompe only but recorded for every disease.
        if disease_filter and disease_filter != "All":
            if disease_filter in df.columns:
                on_form = df[disease_filter] == "Yes"
                has_data = cls._coverage_mask(df, disease_filter)
                df = df[on_form | has_data]

        # Apply field type filter
        if field_type_filter and field_type_filter != "All":
            if "Field Type" in df.columns:
                df = df[df["Field Type"] == field_type_filter]

        # Apply clinical domain filter
        if clinical_domain_filter and clinical_domain_filter != "All":
            if "Clinical Domain" in df.columns:
                df = df[df["Clinical Domain"] == clinical_domain_filter]

        return df

    # ------------------------------------------------------------------
    # Field coverage (observed data, from the coverage snapshot)
    # ------------------------------------------------------------------

    _coverage: Optional[dict] = None
    _coverage_index: Optional[dict] = None

    @classmethod
    def _load_coverage(cls) -> dict:
        if cls._coverage is None:
            if FIELD_COVERAGE_PATH.exists():
                with open(FIELD_COVERAGE_PATH) as f:
                    cls._coverage = json.load(f)
            else:
                cls._coverage = {}
            cls._coverage_index = {
                (e["field_name"], e["file_form"], e["excel_tab"]): e["coverage"]
                for e in cls._coverage.get("fields", [])
            }
        return cls._coverage

    @classmethod
    def has_coverage(cls) -> bool:
        return bool(cls._load_coverage())

    @classmethod
    def get_coverage_metadata(cls) -> dict:
        return cls._load_coverage().get("metadata", {})

    @classmethod
    def get_coverage_summary(cls) -> dict:
        return cls._load_coverage().get("summary", {})

    @classmethod
    def get_field_coverage(cls, field_name: str, file_form: str, excel_tab: str) -> dict:
        """Per-disease {on_form, pct, status} for one field, or {}."""
        cls._load_coverage()
        return (cls._coverage_index or {}).get((field_name, file_form, excel_tab), {})

    @classmethod
    def _coverage_for_row(cls, row) -> dict:
        return cls.get_field_coverage(
            row.get("Field Name"), row.get("File/Form"), row.get("Excel Tab"))

    @classmethod
    def _coverage_mask(cls, df: pd.DataFrame, disease: str) -> pd.Series:
        if not cls.has_coverage() or df.empty:
            return pd.Series(False, index=df.index)
        return df.apply(
            lambda r: cls._coverage_for_row(r).get(disease, {}).get("status") in _HAS_DATA,
            axis=1,
        )

    @classmethod
    def add_coverage_columns(cls, df: pd.DataFrame, disease: Optional[str]) -> pd.DataFrame:
        """
        Add observed-coverage columns.

        With a disease selected: 'On form' (dictionary flag), 'Data present'
        (% of that disease's participants with any value) and 'Note' where the
        two disagree. With no disease: 'Diseases with data'.
        """
        if not cls.has_coverage() or df.empty:
            return df
        df = df.copy()
        cov = df.apply(cls._coverage_for_row, axis=1)
        if disease and disease != "All":
            c = cov.apply(lambda x: x.get(disease, {}))
            df["On form"] = c.apply(lambda x: "Yes" if x.get("on_form") else "No")
            df["Data present"] = c.apply(cls._fmt_pct)
            df["Note"] = c.apply(lambda x: {
                "data_not_on_form": "Has data, but the dictionary does not mark it for this disease",
                "on_form_no_data": "On the form, never recorded",
                "suppressed": "Recorded for fewer than 11 participants",
                "not_in_extract": "Not in the data extract",
            }.get(x.get("status"), ""))
        else:
            df["Diseases with data"] = cov.apply(
                lambda x: ", ".join(d for d, v in x.items() if v.get("status") in _HAS_DATA))
        return df

    @staticmethod
    def _fmt_pct(x: dict) -> str:
        if not x:
            return ""
        if x.get("status") == "suppressed":
            return "<11 participants"
        if x.get("status") == "not_in_extract":
            return "n/a"
        p = x.get("pct")
        return f"{p:.1f}%" if p is not None else ""

    @classmethod
    def get_field_detail(cls, field_name: str) -> Dict[str, Any]:
        """
        Get detailed information for a specific field.

        Args:
            field_name: The field name to look up

        Returns:
            Dictionary with field metadata
        """
        df = cls.load_dictionary()

        if "Field Name" not in df.columns:
            return {}

        match = df[df["Field Name"] == field_name]
        if match.empty:
            return {}

        row = match.iloc[0]
        detail = {}

        # Core info - use actual column names from parquet
        for col in [
            "Field Name",
            "Description",
            "Display Label",
            "Field Type",
            "File/Form",
            "Excel Tab",
            "Column Number",
            "Repeat Group Name",
            "Numeric Ranges",
        ]:
            if col in row.index:
                detail[col] = row[col] if pd.notna(row[col]) else ""

        detail["coverage"] = cls.get_field_coverage(
            row.get("Field Name"), row.get("File/Form"), row.get("Excel Tab"))

        # Disease applicability
        diseases = cls.get_diseases()
        detail["diseases"] = {}
        for disease in diseases:
            if disease in row.index:
                val = row[disease]
                detail["diseases"][disease] = val == "Yes" if pd.notna(val) else False

        return detail

    @classmethod
    def get_summary_stats(cls) -> Dict[str, Any]:
        """
        Get summary statistics for the data dictionary.

        Returns:
            Dictionary with counts and stats
        """
        df = cls.load_dictionary()

        stats = {
            "total_fields": len(df),
            "form_count": 0,
            "excel_tab_count": 0,
            "field_type_count": 0,
            "disease_coverage": {},
        }

        if "File/Form" in df.columns:
            stats["form_count"] = df["File/Form"].nunique()

        if "Excel Tab" in df.columns:
            stats["excel_tab_count"] = df["Excel Tab"].nunique()

        if "Field Type" in df.columns:
            stats["field_type_count"] = df["Field Type"].nunique()

        # Count fields per disease
        for disease in cls.get_diseases():
            if disease in df.columns:
                count = (df[disease] == "Yes").sum()
                stats["disease_coverage"][disease] = count

        return stats

    @classmethod
    def get_display_columns(cls) -> List[str]:
        """
        Get list of columns suitable for table display.

        Returns:
            List of column names
        """
        cols = [
            "Field Name",
            "Description",
            "Clinical Domain",
            "File/Form",
            "Excel Tab",
            "Field Type",
        ]
        # Only include Clinical Domain if curated snapshot is loaded
        if cls.get_data_source() != "curated_snapshot":
            cols.remove("Clinical Domain")
        return cols

    @classmethod
    def check_field_validity(cls, field_name: str, disease: str) -> dict:
        """
        Check if a field is valid for a given disease.

        Returns dict with:
        - valid: True if field is appropriate for this disease
        - reason: Explanation if not valid
        """
        field_lower = field_name.lower()

        # Check if explicitly mislabeled
        mislabeled = MISLABELED_FIELDS.get(disease, [])
        if field_name in mislabeled or field_lower in mislabeled:
            return {
                'valid': False,
                'reason': f'Mislabeled - should not be marked for {disease}'
            }

        # Check if field name indicates another disease
        for other_disease, prefixes in DISEASE_PREFIXES.items():
            if other_disease == disease:
                continue
            for prefix in prefixes:
                if field_lower.startswith(prefix):
                    return {
                        'valid': False,
                        'reason': f'Field prefix suggests {other_disease}, not {disease}'
                    }

        return {'valid': True, 'reason': ''}

    @classmethod
    def add_validity_flags(cls, df: pd.DataFrame, disease: str) -> pd.DataFrame:
        """
        Add validity flags to indicate if fields are appropriate for the disease.

        Args:
            df: DataFrame with Field Name column
            disease: Disease to check validity for

        Returns:
            DataFrame with 'Valid for Disease' and 'Validity Note' columns
        """
        if not disease or disease == "All":
            return df

        df = df.copy()

        validity_results = df['Field Name'].apply(
            lambda x: cls.check_field_validity(x, disease) if pd.notna(x) else {'valid': True, 'reason': ''}
        )

        df['Valid'] = validity_results.apply(lambda x: x['valid'])
        df['Validity Note'] = validity_results.apply(lambda x: x['reason'])

        return df

    @classmethod
    def add_required_flag(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a 'Required' column based on * in Display Label.

        Args:
            df: DataFrame with Display Label column

        Returns:
            DataFrame with 'Required' column added
        """
        df = df.copy()
        if "Display Label" in df.columns:
            df["Required"] = df["Display Label"].astype(str).str.startswith("*")
        else:
            df["Required"] = False
        return df

    @classmethod
    def calculate_completeness(
        cls,
        fields_df: pd.DataFrame,
        disease: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Calculate data completeness (% non-null) for fields.

        Args:
            fields_df: DataFrame of fields from search_fields()
            disease: Disease to filter patients by (optional)

        Returns:
            DataFrame with 'Completeness' column added (% of patients with data)
        """
        from src.analytics.cohorts import get_base_cohort, get_disease_cohort

        fields_df = fields_df.copy()

        # Get patient cohort
        if disease and disease != "All":
            try:
                cohort = get_disease_cohort(disease)
            except:
                cohort = get_base_cohort()
        else:
            cohort = get_base_cohort()

        # Map File/Form to cohort data keys
        form_to_data = {
            "Demographics": cohort.get("demographics", pd.DataFrame()),
            "Diagnosis": cohort.get("diagnosis", pd.DataFrame()),
            "Encounter": cohort.get("encounters", pd.DataFrame()),
            "Log": cohort.get("encounters", pd.DataFrame()),  # Log fields often in encounters
            "Discontinuation": pd.DataFrame(),  # Usually separate
        }

        completeness_values = []
        patient_count = cohort.get("count", 0)

        for _, row in fields_df.iterrows():
            field_name = row.get("Field Name", "")
            form = row.get("File/Form", "")

            data_df = form_to_data.get(form, pd.DataFrame())

            if data_df.empty or field_name not in data_df.columns:
                completeness_values.append(None)
            else:
                # Calculate % non-null
                non_null = data_df[field_name].notna().sum()
                # For encounters, count unique patients with data
                if "FACPATID" in data_df.columns:
                    patients_with_data = data_df[data_df[field_name].notna()]["FACPATID"].nunique()
                    pct = (patients_with_data / patient_count * 100) if patient_count > 0 else 0
                else:
                    pct = (non_null / len(data_df) * 100) if len(data_df) > 0 else 0
                completeness_values.append(round(pct, 1))

        fields_df["Completeness %"] = completeness_values
        return fields_df

    @classmethod
    def format_for_display(cls, df: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
        """
        Format DataFrame for web display.

        Args:
            df: Raw DataFrame from search
            max_rows: Maximum rows to return

        Returns:
            Formatted DataFrame with display columns
        """
        display_cols = cls.get_display_columns()
        available_cols = [c for c in display_cols if c in df.columns]

        result = df[available_cols].head(max_rows).copy()

        # Truncate long descriptions for display
        if "Description" in result.columns:
            result["Description"] = result["Description"].astype(str).str[:150]

        return result

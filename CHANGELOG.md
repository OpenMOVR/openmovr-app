# Changelog

Releases of the OpenMOVR App. Figures cited from this app should name the
version they were read from; each release below states what changed.

Dates are release dates. They are not the date of the underlying data - every
page carries the data extract date in its banner, and that date changes only
when the registry data cut is refreshed.

## v1.0.1, 2026-12-22, Data Release 1.0

App-only changes. No figure changed.

- A Preview banner says the app is from MDA's MOVR team and still in development.
- Every page has a link back to the OpenMOVR website, under the page list.
- Wording cleanup across pages (authorship, Release 1.0 counts, the USNDR-only option
  removed from Disease Explorer).
- `notebooks/app_figures.ipynb` redraws every chart in the app from `stats/`, exactly as
  the app draws it, and saves each as HTML and PNG with an index.

## v1.0.0, 2026-12-18, Data Release 1.0

- **Paired with a numbered data release.** Every figure comes from MOVR Data Hub with
  USNDR Linked, Release 1.0 (December 2026, data to April 1, 2025), the release
  researchers receive with its Data Guide. The app's major and minor version match the
  release, so app 1.0.x carries Release 1.0 and app 1.1.0 will carry Release 1.1. The
  patch number is for app-only fixes that change no figure.
- **3,710 participants at 59 sites** (was 3,743 enrollments). A participant with more
  than one enrollment is counted once. Who is included has not changed.
- **13,006 clinic visits** (was 12,799). Linked USNDR visits are added, and copies of the
  same form are left out.
- **Data Release 1.0 page.** How 3,710 is counted, two figures showing that USNDR linking
  adds visits and not participants, the MOVR Data Hub only options, and why earlier
  versions showed 3,444.
- **USNDR caveat.** USNDR data is included only for participants linked to the MOVR Data
  Hub. MDA hasn't reviewed the rest of the USNDR data for a USNDR only release. If it is
  released, it will be a separate release.
- The banner, footer and every suggested citation name the data release.
- Enrollment charts say a missing or pre-2019 enrollment date is estimated from the first
  visit from 2019 on.

## v0.6.2 (2026-12-02)

- Facility View: the note on withheld site counts sits directly under the participant
  total it explains, instead of above the page.

## v0.6.1 (2026-12-02)

- **Facility View explains withheld sites at the top.** A note says how many sites show
  no count and why (the small-count rule hides sites under 11 together with the next
  smallest), and that their participants are in every total.

- **Facility View totals.** Total Participants summed the published site counts, which
  leaves out the 10 sites whose counts are withheld (58 participants) and showed "3,685.0".
  It now shows the cohort total, 3,743. The average is total over sites, the median counts
  the withheld sites (always the smallest), the range table has a "Withheld" row instead of
  an always-empty "1-10", and the standard deviation, which cannot be computed honestly
  with withheld counts, is replaced by the number of withheld sites.
- DUA pages no longer crash where no secrets file exists (local runs). The "access keys
  not configured" message read the admin email straight from `st.secrets`, which raises
  when there is no secrets file; it now falls back to mdamovr@mdausa.org.

## v0.6.0 (2026-12-02)

- **OpenMOVR look, matching openmovr.github.io.** The OpenMOVR mark replaces the MDA MOVR
  program logo (sidebar, favicon), since the app is an independent OpenMOVR project; the
  data source is still named on every page. Website colors (navy, brand blue, gold), Inter
  for text and Source Serif 4 for headings and figures (`.streamlit/config.toml`). One
  header per page instead of two brand blocks, and a slimmer provenance banner with the
  same dates and wording.
- **Charts.** One Plotly template (`components/theme.py`): a categorical palette from the
  brand blue, checked for color-vision deficiency, a single navy ramp for magnitude, quiet
  axes. Each disease keeps one color on every chart. About 40 hard-coded default colors in
  the clinical summaries now map to the palette. Sites whose count is withheld show as small
  gray dots marked "withheld" instead of large dark ones.
- **Disease from the Diagnosis form everywhere.** One participant is BMD in Diagnosis and
  ALS in Encounters, so the follow-up table read ALS 1,787 and BMD 172. Every table now
  takes disease from Diagnosis: ALS 1,786, BMD 173 (KNOWN_ISSUES SCHEMA-019 in
  movr-clinical-analytics).
- **Naming.** MDA's MOVR Data Hub Study (the MOVR Data Hub, also known as MDA MOVR 1.0),
  MDA's second study, run under the MOVR Data Hub protocol. USNDR was MDA's first study
  (2013 to 2018), with its own protocol. The banner reads "Statistics last generated or
  updated".
- `use_container_width` replaced with `width` (147 calls), ahead of its removal.


- **Home and Community Snapshot no longer overlap.** Home is the front door: what the
  MOVR Data Hub is, four headline numbers, "How to use this app" with a card per page,
  participants by disease and the site map. Every figure meant to be cited is on the
  Community Snapshot, which gains two topics moved from Home, "Enrollment and follow-up"
  (the default) and "Clinical data available" (`components/overview_sections.py`).
- **Grouped navigation.** The sidebar is built with `st.navigation` in `app.py`: Start
  here, Public data, and Data use agreement required. Page addresses are unchanged
  (`/Community_Snapshot`, `/About` and so on), so published links still work. Home moved
  to `views/home.py`. The CSS that labelled the old sidebar is removed.
- Pompe is labelled Pompe, not POM, on Home and the Snapshot. The follow-up tile reads
  "Mean follow-up" with the standard deviation in its help text.

## v0.5.0 (2026-12-02)

- **Official MOVR Data Hub cohort: 3,743 participants at 59 sites** (was 3,444 at 58). A
  participant is in when they have validated enrollment and at least one visit on or after
  January 1, 2019. Participants first followed under USNDR who continued from 2019 are
  included (281), with their earlier visits. Membership comes from visit dates, not the
  USNDR flag, which is wrong in both directions. Every snapshot is regenerated on this
  cohort. `src/analytics/cohorts.get_base_cohort(definition="data_hub_2019")` is the
  default; `definition="usndr_flag"` reproduces figures published before this release.
- **Suppressed counts read as withheld, not zero.** Clinical summaries published a count
  of 1 to 10 as `0` with a suppressed flag (SMA treatments, score bands by age). They are
  now null.
- **Sites.** The 60 to 58 correction in v0.4.0 came from two sites carrying a second
  `_legacy` ID in the published cohort (five exist in the full extract, not five in the
  cohort as v0.4.0 said).
- **Site locations from the team site reference.** The generator reads `movr_sites.csv`
  (OneDrive, DDR Operations) before the older tracker spreadsheet. Sites 1408 (Madison, WI)
  and 1348 (Portland, OR, location still to be confirmed) are now on the map.
- **Site map caption.** It read "56 sites across 33 states + DC", counting DC as a state and
  leaving out the sites not on the map. It now reads 59 sites, 58 on the map across 33 states
  and DC, and names the site in Puerto Rico.
- Cohort wording on the Community Snapshot, About and the Disease Explorer switch now
  describes the new definition.

## v0.4.0 (2026-12-02)

- **Small counts, every shape.** A scan of all published snapshots found participant counts
  from 1 to 10 well beyond the pooled buckets: open categories (education, insurance, diagnosis
  values, LGMD subtypes), age bands, per-site counts, lone measures ("uninsured: 1") and named
  totals. `utils/suppression.enforce_min_cell()` now runs as the last step of every generator
  and over the committed files: categories are pooled, adjacent bins merged, per-site counts
  blanked in groups of at least two totalling 11 or more, and lone measures blanked. "No
  ambulation data" stays published as a completeness figure.
- **Enrollment timeline.** Published by disease and calendar quarter, with quarters combined
  where fewer than 11 enrolled. The state x disease x month table (1,430 of 1,464 rows under
  11) is no longer published. Charts on Home, Disease Explorer, Facility View and the
  clinical summaries read the new shape (`components/enrollment.py`).
- **Sites counted once.** Five sites carried a second `<id>_legacy` facility ID, so the site
  count read 60. They are merged before counting: 58 sites.
- **Study dates and naming.** MDA's MOVR Data Hub Study (the MOVR Data Hub), MDA MOVR 1.0
  protocol, from January 1, 2019. Earlier visits are USNDR-protocol data, kept for
  participants with data from 2019 on. Enrollment dates before 2019 or missing are set to the
  first visit from 2019 (3 corrected, 18 filled). USNDR is defined and cited on About, the
  Community Snapshot and the Disease Explorer, and the retrospective-data protocol text is on
  About and in the Snapshot's methods.
- **Small-cell fix (published snapshots).** 25 "Suppressed (n<11)" buckets in the v0.3.0
  snapshots published a pooled count below 11, and some held a single category, so its exact
  count was visible under another name. Pooling now lives in `utils/suppression.py`: a pool is
  always 11 or more and holds at least two categories, folding in the next smallest category
  when needed (labelled, e.g. "Female (incl. categories under 11)"). All five generators use it,
  and `scripts/repair_small_cell_pools.py` applied it to the committed snapshots without
  regenerating anything else. `tests/test_suppression.py` pins the rule.
- Ambulatory status: plain-language explanations of suppression, of why "no ambulation data"
  is published, and of how agreement is measured (now per person, with per visit as a
  cross-check), plus a "Known data quality issues" section (method 1.3).

### Added

- **Ambulatory status on the Community Snapshot**, by disease, at each
  participant's most recent assessed visit. Current ambulatory status
  (`curramb`) is used first for every disease. Where it is blank, fields that
  answer the same question fill the gap: wheelchair use (DMD, BMD, FSHD,
  LGMD, Pompe), the ALSFRS-R walking item and loss of ambulation (ALS), a
  recorded timed 10-meter walk, and for SMA "never walked independently" from
  age 2 as a flagged lower-confidence last resort. ALS loss of ambulation is
  also flagged lower confidence (about 84% agreement). Every field used is listed per
  disease with how many participants it filled, and each fill-in field's
  agreement with current ambulatory status is published (96 to 98% for
  wheelchair use). Includes recommendations for analysts, citation guidance
  and downloads.
- **Frequently requested figures** index at the top of the Community
  Snapshot, linking to each section.
- **Data present** beside **On form** in the Data Dictionary, per disease,
  from `stats/field_coverage.json`. The field detail shows both for every
  disease.

### Fixed

- The Data Dictionary hid fields that are recorded for a disease but not
  marked for it in the MDA data dictionary. `curramb` (current ambulatory
  status) is marked for Pompe only and is recorded for 57 to 75% of
  participants in every other disease; filtering by SMA did not show it.
  Filtering by disease now includes fields that are on the form or have data.
- The "Calculate Completeness %" button needed participant-level files and
  could not work on the public app. It is now shown only when the coverage
  snapshot is absent.

### Changed

- `ambulatory_snapshot.json` and `field_coverage.json` are produced in
  `movr-clinical-analytics` (`scripts/openmovr/`) and copied here by its
  `export_to_app.py`, which checks small cells and identifiers before
  copying. They are not generated in this repo.

## v0.3.0 (2026-09-28)

### Added

- **Community Snapshot page** (`pages/0_Community_Snapshot.py`), the first
  public page, covering study-wide demographics, health insurance and the
  minimum diagnosis elements collected comparably across all seven disease
  types. Previously insurance was reported only per disease, so no
  community-level coverage figure could be cited from a public source.
- Health insurance reported four ways: overall, by disease, by named disease
  group, and by age band at enrollment. ALS is roughly half the registry, is
  adult-onset and is predominantly Medicare-covered, so a single study-wide
  percentage is driven by ALS and describes the other six conditions poorly.
  Reporting the groupings side by side is what makes a cited figure
  unambiguous.
- Methods tab stating the source field, the denominator rule, multi-select
  handling, small-cell suppression and the point-in-time nature of the data.
- Suggested citation, with worked examples showing that a figure cited
  without its population is not supported by the page.
- `community_profile` section in `stats/database_snapshot.json`, exposed
  through `StatsAPI.get_community_profile()` and
  `StatsAPI.get_insurance_profile()`.
- CSV and JSON downloads for each breakdown.

### Changed

- The prototype banner is now a data provenance banner. It states three
  dates that a citation needs and keeps them distinct: the data extract
  (what the numbers describe), the statistics generation date (when the
  aggregates were computed) and the app version. The previous banner led
  with "Proof-of-Concept Prototype", which read as a caveat on the data
  rather than on the interface. The development caveat remains, scoped to
  the interface.
- Version badges keep the version, which a citation needs, and drop
  "(Prototype)". The per-feature maturity table on the About page is
  unchanged.
- The About page version history now retains prior releases, so a figure
  cited against a given version can be identified later.

### Fixed

- The snapshot generator silently wrote null coordinates for every site when
  `pgeocode` was unavailable, which empties the Facility View map.
  `pgeocode` is an optional dependency and needs network access on first
  use, so this was easy to trip into. Coordinates already in the committed
  snapshot are now reused as a fallback.
- The app version in the sidebar CSS was hardcoded and had to be updated by
  hand alongside `config/settings.py`. It is now substituted from
  `APP_VERSION`.
- Timestamped snapshot backups written by the generator are gitignored.

## v0.2.0 (2026-02-10)

### Added

- Public dashboard with aggregated enrollment, disease distribution and
  longitudinal metrics.
- Disease Explorer with demographic breakdowns, diagnosis profiles and
  Clinical Summary Preview.
- Clinical Analytics for DMD, LGMD, ALS and SMA, organized by clinical
  domain (DUA required).
- Curated Data Dictionary covering 1,024 fields across 19 clinical domains.
- Anonymized site map with per-disease filtering across 60+ participating
  sites.
- Disease-specific therapies tracking (gene therapy, antisense, ERT,
  disease-modifying).
- Cumulative and monthly enrollment charts, per disease and across the
  registry.
- Site Analytics with site-vs-overall comparisons (DUA required).
- Download Center for data exports (DUA required).
- Facility View with top-site rankings and geographic distribution.

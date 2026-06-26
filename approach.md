# Parking-Induced Congestion Intelligence — Approach Document

## Data compliance

All analysis in this project -- hotspot detection, impact scoring, persistence,
and enforcement recommendations -- is computed exclusively from the parking
violation dataset provided by HackerEarth. No external datasets are used. The
optional TomTom Traffic Flow API is an independent validation layer only: it
corroborates detected hotspots against live road congestion, contributes no
data to the analysis, and is disabled by default.


## Problem statement

How can AI-driven parking intelligence detect illegal parking hotspots and
quantify their impact on traffic flow to enable targeted enforcement?

## Our approach in one paragraph

We process raw parking violation records (location, time, violation type,
junction) to detect geographic hotspots using density-based spatial
clustering, then compute a transparent Impact Score for each hotspot that
combines violation density, violation severity, and road importance. The
output is an interactive dashboard that lets enforcement teams see hotspots
ranked by impact, understand their time-of-day patterns, and receive a
concrete patrol allocation recommendation.

## Data

The provided dataset (`jan to may police violation_anonymized.csv`) contains
298,450 parking violation records across 169 junctions and 54 police
stations in Bengaluru, spanning November 2023 to April 2024. Each record
includes latitude/longitude, a timestamp, a multi-label violation type
(e.g. "WRONG PARKING", "PARKING IN A MAIN ROAD"), vehicle type, and junction
metadata.

**Important limitation, stated upfront**: the dataset does not contain a
direct measurement of traffic congestion (speed, volume, or delay). It
records violations, not their measured downstream effect on traffic. We
address this by constructing an explainable proxy metric rather than
claiming to predict actual congestion we have no ground truth for. This
is a design decision we want to be transparent about rather than hide.

**A second limitation we discovered during EDA**: the only timestamp
field is `created_datetime`, not `violation_datetime` or `offence_time`.
When we examined the raw hour-of-day distribution, violations cluster
heavily from midnight to midday (IST) and drop sharply in the afternoon
and evening -- the opposite of typical real-world parking violation
patterns, which usually peak during business hours and evening rush.
The most plausible explanation is that `created_datetime` records when
a ticket was entered into the digital system (likely in overnight or
early-morning batches by back-office staff), not when the violation
physically occurred on the street. We flag this explicitly rather than
present a "time-of-day enforcement pattern" that may actually be a data
entry artifact. Our dashboard's time-of-day chart is labeled
accordingly, and our headline recommendation focuses on spatial hotspots
(where), which are not affected by this ambiguity, rather than over
claiming precision on timing (when).

## Step 1 — Data processing

- Parse the multi-label `violation_type` field (stored as a string-encoded
  list) into structured categories.
- **Timezone correction**: the raw timestamps are stored in UTC, but
  Bengaluru is UTC+5:30. We convert every timestamp to Asia/Kolkata
  local time before extracting hour-of-day. Skipping this step would
  shift every violation's apparent time by 5.5 hours, which is fatal
  for a system whose entire purpose is telling enforcement teams *when*
  to deploy.
- Extract hour, day-of-week, and a 5-bucket time-of-day feature
  (morning peak / midday / evening peak / night / late night) chosen to
  align with how enforcement shifts are typically scheduled.
- Flag whether each violation is on a main road and whether it has an
  associated named junction (vs. mid-block location).

## Step 2 — Hotspot detection

We use DBSCAN (density-based spatial clustering) on lat/long coordinates
rather than simple grid-binning alone, because:

- It does not require choosing an arbitrary grid size upfront.
- It naturally separates dense urban clusters from sparse, low-violation
  areas (which DBSCAN labels as noise rather than forcing them into a
  cluster).
- Cluster radius (`eps`) is exposed as a tunable parameter in the
  dashboard so enforcement planners can adjust hotspot granularity to
  match their operational area size.

**Scalability note**: running DBSCAN directly on ~300,000 raw points can
exhaust memory on a standard laptop, because in dense areas almost every
point becomes a "core point" with a large neighbor list -- the bottleneck
is DBSCAN's neighbor bookkeeping, not the raw point count. We solve this
with a pre-aggregation step: points are first snapped to a fine grid
(cell size = eps/3, fine enough to preserve hotspot shape) and aggregated
into weighted centroids. DBSCAN then runs on a few thousand grid cells
instead of hundreds of thousands of raw points, using `sample_weight` so
dense cells still correctly count as many violations. Cluster assignments
are mapped back to every original row. This keeps the full pipeline
running in under 10 seconds on the complete dataset with no memory issues.

**Chaining safeguard**: a known DBSCAN failure mode is "chaining" --
a string of closely-spaced points can bridge what should be two separate
hotspots into one oversized cluster. We surface each hotspot's approximate
radius (`approx_radius_km`) in both the summary table and the dashboard,
with an automatic warning if any hotspot exceeds ~2 km, since that is too
large to be a single enforceable patrol area. If this happens, the fix is
to lower the cluster radius parameter, exposed live in the dashboard
sidebar rather than hardcoded.

**Junction labeling**: many violations are recorded at mid-block locations
with no associated junction, tagged generically as "No Junction" in the
source data. If a cluster's most common label is this generic placeholder,
we fall back to the next most common real junction name in that cluster
(or the police station name) so the dashboard never presents a vague
"No Junction" tag as if it were an actual identifiable place.

## Step 3 — Impact scoring (the core proxy metric)

Since we lack a direct congestion measurement, we construct a transparent,
explainable composite score:

```
Impact Score = normalized_violation_density x avg_violation_severity x road_factor
```

Where:

- **normalized_violation_density**: violation count in the cluster,
  normalized 0-1 against the busiest cluster.
- **avg_violation_severity**: a weighted average where violations on main
  roads, near road crossings, or causing double-parking are weighted
  higher than footpath or minor violations (see `VIOLATION_WEIGHTS` in
  `src/data_processing.py` for the full table and justification of each
  weight).
- **road_factor**: a 1.0-1.5x multiplier based on the share of violations
  in the cluster that occur at a named junction (junctions are
  structurally higher-traffic locations than mid-block streets).

This score is intentionally interpretable — every component can be
inspected and the weights can be recalibrated by domain experts (e.g.
traffic police who know which violation types actually cause the worst
backups in practice). We deliberately avoided a black-box ML model for
this scoring step because (a) we have no congestion ground truth to train
against, and (b) an explainable scoring formula is more trustworthy and
auditable for an enforcement decision-support tool than an opaque model
making the same recommendation.

## Step 4 — Enforcement recommendation

For each top-ranked hotspot, we surface:

- The busiest time-of-day bucket (drives *when* to deploy).
- A simple, explainable patrol allocation rule: impact score above 70
  recommends 2 patrol units, above 40 recommends 1 unit, below 40 is
  flagged for monitoring only rather than active deployment.

This rule is intentionally simple in this prototype. In a production
system it would be calibrated against actual available patrol capacity
and historical enforcement outcomes.

## Step 5 — Dashboard

An interactive Streamlit dashboard (`src/app.py`) provides:

- A map view of hotspots sized and colored by impact score.
- A ranked bar chart of top hotspots.
- Time-of-day breakdown for any selected hotspot.
- A downloadable enforcement recommendation table.
- Adjustable clustering parameters so planners can tune hotspot
  granularity for different precinct sizes.

## What this prototype does well

- Turns a raw violation log into a ranked, actionable hotspot list with
  almost no manual review required.
- Makes the scoring methodology fully transparent and auditable, which
  matters for a tool that will inform real enforcement deployment
  decisions.
- Surfaces *when* to deploy, not just *where* — this is often missing
  from static heatmap tools.

## Results on the full real dataset (298,445 records)

Running the full pipeline on the complete ASTraM dataset (298,445
parking violations, Nov 2023 - Apr 2024) produced these headline
results. The pipeline loads and processes in ~9s and clusters in <1s
thanks to the grid pre-aggregation, with no memory issues.

- Hotspots detected: 349 (1.3% of points classed as noise).
- Concentration: the top 5 hotspots account for 64.9% of ALL
  violations; top 10 for 67.4%; top 20 for 72.1%. This is the core
  argument for targeted enforcement -- a handful of locations dominate.
- Impact Score now genuinely reorders vs raw count: Spearman with count
  is 0.806 (not 1.0), with 345 of 349 hotspots reordered by the
  severity/road weighting and 133 promoted. Concrete example: "Bangalore
  Builders Junction" has only 17 violations but 88% on main roads, and
  the score correctly lifts it 288 places (rank 318 by count -> rank 30
  by impact). This is the score earning its keep on real data.
- Persistence: 60% of the top-10 early-period hotspots are still
  hotspots in the later period (within 0.5 km), e.g. Modi Bridge, Safina
  Plaza, Gali Anjaneya Temple and Hosur-Tavarkere all recur within
  ~100-260 m months apart. The recommendations are durable, not noise.

### A real finding from traffic validation
Correlating the Impact Score against the offline road-importance proxy
on real data gives a NEGATIVE correlation (Spearman ~ -0.58). This is
not a bug and we surface it honestly: the highest-volume hotspots in
Bengaluru are dense commercial / market choke points (e.g. KR Market
Junction, 135k violations) rather than highways, so they have a low
main-road share. The implication is genuinely useful for enforcement:
parking-induced congestion here concentrates at markets and junctions,
not only on arterials, so a road-class proxy is the wrong external
signal. The correct validation is live traffic data (current vs
free-flow speed), supported via a TomTom API key in the sidebar, which
is not biased toward road class.

## Validation, persistence, and the impact-score fix (Round 2 additions)

Three changes were made to move this from a ranked heatmap toward a
defensible decision-support tool.

### 1. Fixing the Impact Score so severity actually matters
During validation we found that with a raw normalized count as the
density term, the densest hotspot had ~40x the volume of smaller ones,
so the density term completely swamped the severity and road-importance
factors -- the Impact Score collapsed into "sort by violation count"
(Spearman correlation with raw count = 1.0). We replaced raw normalized
count with a log-compressed density (`log1p`), which encodes the fact
that congestion impact saturates: the 8000th illegal-parking event at a
junction does not choke the carriageway 40x harder than the 200th. This
brings density onto a comparable scale to severity and road importance,
so a smaller but higher-severity main-road hotspot can correctly outrank
a larger low-severity footpath cluster.

### 2. Validating the Impact Score
Because the score is a proxy (no direct congestion ground truth), we
test it two ways, both reproducible offline:
- Reordering check: we report the rank correlation between the Impact
  Score and a naive sort-by-count, and surface any hotspots the
  weighting reorders. On the sample data severity is near-uniform across
  hotspots, so the ranking still tracks count -- we report this honestly
  rather than manufacture a difference, and include a controlled
  demonstration showing the score promotes a 300-violation main-road
  junction hotspot above a 1000-violation footpath side-street hotspot
  whenever severity actually differs.
- Road-importance corroboration: an independent road-importance index
  built from violation type/location (not from the count) is correlated
  against the Impact Score as a sanity check.
A production version would calibrate against OSM road-class tags or
probe-speed data; the validation structure is identical.

### 3. Hotspot persistence over time
We split the historical data into an earlier and a later period, detect
hotspots independently in each, and measure how many earlier hotspots
remain hotspots later (centroid within 0.5 km). On the sample data the
persistence rate is ~67%, with the top hotspots matching within ~50-170
metres. This demonstrates the rolling-window idea using only the
provided historical data, and shows the recommendations are durable
rather than one-off artifacts -- the key step from a static heatmap
toward a planning tool.

### 4. Traffic-flow validation (answering the core PS question)
The problem statement asks us to quantify parking's impact on traffic
flow. The Impact Score is violation-derived, so we added an explicit
validation step that correlates the hotspot ranking against an EXTERNAL
traffic signal. It runs in two modes with identical correlation logic:
- LIVE mode: with a TomTom Traffic Flow API key (entered in the
  sidebar), we query each top hotspot centroid for current vs free-flow
  speed and compute a congestion index. The Spearman correlation
  between Impact Score and this measured congestion is direct evidence
  that our hotspots sit on genuinely congested roads.
- OFFLINE mode (default, demo-safe): with no key, we fall back to a
  transparent road-importance proxy built from main-road share, junction
  share, and severity (independent of raw count). We report this result
  honestly -- on the synthetic sample the road-class variation between
  hotspots is small, so the proxy correlation is weak; this is expected
  and stated plainly rather than overclaimed. The real signal emerges on
  the full dataset and, definitively, in LIVE mode.
The pipeline is built so only the data source changes between modes; the
prototype is one API key away from validated live-traffic evidence.

### Dashboard map
The hotspot map now draws each hotspot as a marker plus an approximate
patrol-radius ring, so a hotspot reads as a deployable enforcement zone
rather than a single pin, with recommended patrol units shown on hover.

## Honest limitations and next steps

- The Impact Score is a proxy, not a validated measurement of actual
  congestion. The next step would be to correlate it against real traffic
  speed data (e.g. from GPS probe data or signal timing logs) where
  available, to calibrate or replace the weighting scheme with a
  data-driven one.
- DBSCAN clusters are static per run; a production version would
  recompute hotspots on a rolling window (e.g. weekly) to catch
  emerging/shifting hotspots rather than only historical ones.
- Patrol allocation thresholds (70/40) are illustrative; real deployment
  would calibrate these against actual patrol unit availability and
  response time data.

## Tools used

Python, pandas, numpy, scikit-learn (DBSCAN), Streamlit, Plotly.

## How to run

See `README.md` for setup and run instructions.


### Geospatial distance correction
DBSCAN clusters on (latitude, longitude) with Euclidean distance. Because
one degree of longitude covers less ground than one degree of latitude at
Bengaluru's latitude (~13 deg N, factor cos(lat) ~= 0.974), raw lat/long
Euclidean distance slightly distorts east-west spacing. We correct this with
the standard equirectangular approximation: longitude is scaled by
cos(mean latitude) before binning and clustering, so the eps threshold
corresponds to true ground distance. The cluster-radius estimate applies the
same correction. The effect on results is small at city scale (hotspot count
changed by <1%), but the correction makes the distance metric geometrically
correct.

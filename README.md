# RollGuard — Electoral Roll Integrity System

RollGuard is a Python 3 prototype for Indian electoral roll search, duplicate voter detection, officer audit review, and polling booth rebalancing using synthetic voter datasets.

---

## Key Features

- **Phonetic & BM25 Voter Search**: Multi-field inverted index and Okapi BM25 ranking (`k1 = 1.5`, `b = 0.75`) with query normalization (`Mohd`/`Mohammad`, single-letter initials) and Metaphone-style phonetic matching.
- **Duplicate Detection (Blocking & Name Similarity)**: MapReduce-style multi-pass blocking with separate first-name and surname Jaro-Winkler similarity, demographic hard-rejection rules (gender mismatch or age gap > 3), and supporting household evidence.
- **Duplicate Review Workflow & Audit Log**: Interactive review queue with `All pairs` / `Definite (score 0.85+)` / `Probable (0.72-0.85)` filters, live remaining counts, field-by-field comparison table highlighting key discrepancies, sidebar officer identification, SQLite append-only audit logging, officer summaries, and CSV export.
- **Booth Planner & Rebalancing Suggestions**: Overloaded booth detection (`> 1200` voters), split household inspection (excluding injected duplicates), grouped Before/After bar charts, route summaries, and household-preserving rebalancing suggestions with two strategies (`Least disruption (smallest households first)` and `Fewest moves (largest households first)`) plus CSV export.
- **Dashboard Speed-ups**: Resource/data caching for datasets, inverted index, dedup views, and voter lookup; per-tab `@st.fragment` partial reruns; and precomputed evaluation metrics cached to `warehouse/metrics_cache.json`.

---

## Quick Start

Clone the repository, create a virtual environment, and install dependencies:

```bash
git clone <your-repo-url>
cd rollguard
python -m venv venv
# On Windows: venv\Scripts\activate
# On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Run the end-to-end pipeline (generates synthetic data, writes Parquet/JSON lakehouse partitions, builds search index, runs deduplication, evaluates IR/dedup metrics, and saves `warehouse/metrics_cache.json`):

```bash
python run_pipeline.py
```

Launch the interactive Streamlit dashboard:

```bash
streamlit run app.py
```

Run the unit test suite:

```bash
python -m pytest tests -q
```

> **Note:** The SQLite audit database (`rollguard_audit.db`) is created automatically on startup and populated on the first officer decision. If `warehouse/` is absent, `app.py` also generates default synthetic voter data automatically on first launch.

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml               # RollGuard theme and minimal toolbar config
├── rollguard/
│   ├── phonetics.py              # Metaphone-style phonetic encoder with alias table
│   ├── data_generator.py         # Synthetic Indian voter & duplicate pair generator
│   ├── hdfs_lake.py              # Local HDFS simulator (Parquet + JSON partitions)
│   ├── inverted_index.py         # Multi-field postings lists with phonetic keys
│   ├── bm25_ranker.py            # Okapi BM25 scorer and substring baseline
│   ├── deduplication_engine.py   # Multi-pass blocking and pairwise Jaro-Winkler scorer
│   ├── booth_rebalancer.py       # Overloaded booths, split families, and rebalancing planner
│   ├── database.py               # SQLite append-only audit log (`rollguard_audit.db`)
│   └── evaluator.py              # Standard & Leave-Self-Out IR and dedup evaluation
├── tests/
│   ├── test_bm25.py              # Inverted index & BM25 unit tests
│   ├── test_dedup.py             # Deduplication, blocking, evaluation & rebalancing tests
│   └── test_phonetics.py         # Phonetic encoder unit tests
├── app.py                        # Streamlit four-tab RollGuard dashboard
├── run_pipeline.py               # End-to-end CLI pipeline runner
├── benchmark_scale.py            # Multi-scale runtime & comparison-reduction benchmark
├── requirements.txt              # Python package dependencies
└── README.md                     # Project documentation
```

---

## Known Limitations

- **Synthetic Data**: Evaluated on generated synthetic voter rolls and injected duplicates rather than real electoral rolls.
- **Simplified Phonetic Encoder**: `rollguard/phonetics.py` uses a simplified Metaphone-style encoder with a small hardcoded alias table for common Indian name variants rather than full Double Metaphone.
- **Fixed Thresholds**: Classification cutoffs (`0.85` for definite, `0.72` for probable) are fixed heuristic thresholds rather than learned parameters.
- **Locally Simulated Big Data Stack**: HDFS directory partitioning and MapReduce blocking are simulated locally in pure Python without a distributed Hadoop/Spark cluster.

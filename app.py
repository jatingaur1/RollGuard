"""
app.py — RollGuard Streamlit Dashboard
Four tabs: Voter Search, Duplicate Review, Booth Planner, Insights and Audit
"""
import streamlit as st
import pandas as pd
import altair as alt
import uuid
import os
import time
import json

from rollguard import data_generator, hdfs_lake, inverted_index, bm25_ranker
from rollguard import deduplication_engine, booth_rebalancer, evaluator, database

st.set_page_config(
    page_title="RollGuard - Electoral Roll Integrity System",
    page_icon="RollGuard - Electoral Roll Integrity System",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    [data-testid="stMetric"] {
        background-color: #EAF0F7;
        border: 1px solid #D0DCEB;
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

fragment_decorator = st.fragment if hasattr(st, "fragment") else (lambda fn: fn)
METRICS_CACHE_PATH = os.path.join("warehouse", "metrics_cache.json")
DEFAULT_SEED = 42
HIGHLIGHT_DIFF_FIELDS = {"Name", "Relative Name", "Age", "House No", "Address"}
FILTER_LABELS = {
    "all": "All pairs",
    "definite": "Definite (score 0.85+)",
    "probable": "Probable (0.72-0.85)",
}

# ── Session State Initialisation ─────────────────────────────────
if "queue_pos" not in st.session_state:
    st.session_state.queue_pos = 0
if "officer_name" not in st.session_state:
    st.session_state.officer_name = ""
if "dedup_filter_radio" not in st.session_state:
    st.session_state.dedup_filter_radio = "all"
if "audit_write_error" not in st.session_state:
    st.session_state.audit_write_error = ""

# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.title("RollGuard")
    st.write("Intelligent electoral roll integrity, voter search and booth rebalancing.")
    st.caption("Prototype on synthetic data")
    st.divider()
    st.text_input(
        "Officer name:",
        key="officer_name",
        placeholder="Enter name to enable Retain / Purge",
    )

st.title("RollGuard - Electoral Roll Integrity System")

# ── Data Loading & Heavy Computation Caching ─────────────────────
@st.cache_resource
def load_data_and_gt():
    t0 = time.time()
    if not os.path.exists("warehouse"):
        return None, None
    df = hdfs_lake.read_all("warehouse")
    gt_path = os.path.join("warehouse", "ground_truth.csv")
    gt_df = pd.read_csv(gt_path) if os.path.exists(gt_path) else pd.DataFrame()
    print(f"[TIMING] Data loading: {time.time() - t0:.4f}s")
    return df, gt_df

@st.cache_resource
def build_search_index(_df):
    t0 = time.time()
    idx = inverted_index.build_index(_df)
    print(f"[TIMING] Index building: {time.time() - t0:.4f}s")
    return idx

@st.cache_resource
def compute_dedup_results(_df):
    t0 = time.time()
    results_list, stats = deduplication_engine.run_dedup(_df)
    print(f"[TIMING] Deduplication: {time.time() - t0:.4f}s")
    return results_list, stats

@st.cache_resource
def prepare_dedup_views(_results_list):
    results_sorted = sorted(
        _results_list,
        key=lambda x: (0 if x[3] == "definite" else 1, -x[2])
    )
    return {
        "all": results_sorted,
        "definite": [p for p in results_sorted if p[3] == "definite"],
        "probable": [p for p in results_sorted if p[3] == "probable"],
    }

@st.cache_resource
def build_voter_lookup(_df):
    return _df.set_index("voter_id", drop=False).to_dict(orient="index")

@st.cache_data
def compute_rebalancing(_df, capacity, exclude_ids_tuple, strategy="least_disruption"):
    exc = set(exclude_ids_tuple) if exclude_ids_tuple else None
    return booth_rebalancer.recommend_rebalancing(
        _df, capacity=capacity, exclude_ids=exc, strategy=strategy
    )

@st.cache_data
def get_booth_stats_cached(_df):
    return booth_rebalancer.get_booth_stats(_df)

def _parse_record_id(val):
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except Exception:
            pass
    if isinstance(val, dict):
        return str(val.get("voter_id", val))
    return str(val).strip('"').strip("'")

def load_decided_pairs_from_db():
    t0 = time.time()
    all_logs = database.get_all_decisions()
    decided = set()
    for log in all_logs:
        ra = _parse_record_id(log.get("record_a", ""))
        rb = _parse_record_id(log.get("record_b", ""))
        if ra and rb:
            decided.add((ra, rb))
            decided.add((rb, ra))
    print(f"[TIMING] Decision lookup (DB load): {time.time() - t0:.4f}s")
    return decided

def load_metrics_cache(expected_row_count, expected_seed=DEFAULT_SEED):
    if not os.path.exists(METRICS_CACHE_PATH):
        return None
    try:
        with open(METRICS_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        fp = data.get("fingerprint", {})
        if fp.get("row_count") != expected_row_count or fp.get("seed") != expected_seed:
            return None
        if not all(k in data for k in ("ir_table_1", "ir_table_2", "dedup_whole")):
            return None
        return data
    except Exception:
        return None

def format_ir_tables(comp_std, comp_lso):
    rows_std = []
    for q_set in ['Name only', 'Name + Relative', 'Name + Rel + House']:
        for method in ['BM25', 'Baseline']:
            m = comp_std[q_set][method]
            rows_std.append({
                "Query Set": q_set,
                "Method": method,
                "Hit@1": f"{m['Hit@1']:.4f}",
                "Hit@5": f"{m['Hit@5']:.4f}",
                "P@5": f"{m['P@5']:.4f}",
                "MRR": f"{m['MRR']:.4f}",
                "MAP": f"{m['MAP']:.4f}"
            })
    df_std = pd.DataFrame(rows_std)

    rows_lso = []
    for q_set in ['Name only', 'Name + Relative', 'Name + Rel + House']:
        for method in ['BM25', 'Baseline']:
            m = comp_lso[q_set][method]
            rows_lso.append({
                "Query Set": q_set,
                "Method": method,
                "Hit@1": f"{m['Hit@1']:.4f}",
                "Hit@5": f"{m['Hit@5']:.4f}",
                "MRR": f"{m['MRR']:.4f}",
                "MAP": f"{m['MAP']:.4f}"
            })
    df_lso = pd.DataFrame(rows_lso)
    return df_std, df_lso

def format_dedup_table(dedup_whole):
    return pd.DataFrame([
        {
            "Level": "Definite only",
            "Precision": f"{dedup_whole['Definite']['Precision']:.4f}",
            "Recall": f"{dedup_whole['Definite']['Recall']:.4f}",
            "F1": f"{dedup_whole['Definite']['F1']:.4f}",
        },
        {
            "Level": "Definite + Probable",
            "Precision": f"{dedup_whole['Definite+Probable']['Precision']:.4f}",
            "Recall": f"{dedup_whole['Definite+Probable']['Recall']:.4f}",
            "F1": f"{dedup_whole['Definite+Probable']['F1']:.4f}",
        },
    ])

def compute_and_save_metrics(_index, _df, _gt_df, _results_list, seed=DEFAULT_SEED):
    t0 = time.time()
    comp_std = evaluator.compare_bm25_vs_baseline(_index, _df, _gt_df, exclude_self=False)
    comp_lso = evaluator.compare_bm25_vs_baseline(_index, _df, _gt_df, exclude_self=True)
    dedup_eval = evaluator.evaluate_dedup(_results_list, _gt_df)
    metrics_cache = {
        "fingerprint": {
            "row_count": int(len(_df)),
            "seed": seed,
        },
        "ir_table_1": comp_std,
        "ir_table_2": comp_lso,
        "dedup_whole": {
            level: {
                "Precision": float(dedup_eval[level]["Precision"]),
                "Recall": float(dedup_eval[level]["Recall"]),
                "F1": float(dedup_eval[level]["F1"]),
                "TP": int(dedup_eval[level]["TP"]),
                "FP": int(dedup_eval[level]["FP"]),
                "FN": int(dedup_eval[level]["FN"]),
                "predicted_count": int(dedup_eval[level]["predicted_count"]),
            }
            for level in ("Definite", "Definite+Probable")
        },
    }
    os.makedirs(os.path.dirname(METRICS_CACHE_PATH), exist_ok=True)
    with open(METRICS_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_cache, f, indent=2)
    print(f"[TIMING] IR & dedup metrics computation: {time.time() - t0:.4f}s")
    return metrics_cache

gt_path = os.path.join("warehouse", "ground_truth.csv")
if not os.path.exists("warehouse") or not os.path.exists(gt_path):
    with st.spinner("Preparing data..."):
        gen_df, gen_gt_df = data_generator.generate_data(
            n_voters=12000, n_duplicates=350, seed=DEFAULT_SEED
        )
        os.makedirs("warehouse", exist_ok=True)
        gen_gt_df.to_csv(gt_path, index=False)
        hdfs_lake.write_to_lake(gen_df, "warehouse")

with st.spinner("Loading RollGuard..."):
    df, gt_df = load_data_and_gt()

    if df is None or df.empty:
        st.warning("⚠️ No data found. Run `python run_pipeline.py` first to generate data.")
        st.stop()

    index = build_search_index(df)
    if not database.init_db():
        st.warning("⚠️ Could not initialize the audit database (storage may be read-only). Decisions may not be saved.")

    results_list, dedup_stats = compute_dedup_results(df)
    dedup_views = prepare_dedup_views(results_list)
    voter_lookup = build_voter_lookup(df)

    overloaded = booth_rebalancer.get_overloaded_booths(df)
    exclude_ids = set(gt_df["duplicate_voter_id"]) if (gt_df is not None and not gt_df.empty and "duplicate_voter_id" in gt_df.columns) else None
    split_fams = booth_rebalancer.get_split_families(df, exclude_ids=exclude_ids)
    n_split = split_fams["family_id"].nunique() if not split_fams.empty else 0

    if "decided_pairs" not in st.session_state:
        st.session_state.decided_pairs = load_decided_pairs_from_db()

    n_decisions = database.get_decision_count()

# ── Metric Cards ─────────────────────────────────────────────────
mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
mcol1.metric("Total Voters", f"{len(df):,}")
mcol2.metric("Candidate Duplicate Pairs", f"{len(results_list):,}")
mcol3.metric("Overloaded Booths", f"{len(overloaded):,}")
mcol4.metric("Split Families", f"{n_split:,}")
mcol5.metric("Decisions Logged", f"{n_decisions:,}")

st.write("")

# ── Tabs ─────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Voter Search",
    "Duplicate Review",
    "Booth Planner",
    "Insights and Audit"
])

# ═══════════════════════════════════════════════════════════════
# TAB 1 — Voter Search
# ═══════════════════════════════════════════════════════════════
@fragment_decorator
def render_voter_search():
    st.header("Voter Search (BM25)")
    query = st.text_input("Search by name, EPIC number, or address:", key="search_query")

    if query:
        results = bm25_ranker.rank(query, index, top_k=20)
        if results:
            rows = []
            for voter_id, score in results:
                if voter_id in index.doc_id_map:
                    rec = index.doc_id_map[voter_id].copy()
                    rec["score"] = round(score, 4)
                    rows.append(rec)
            if rows:
                result_df = pd.DataFrame(rows)
                display_cols = ["voter_id", "name", "relative_name", "age",
                                "gender", "epic_no", "booth_id", "score"]
                available_cols = [c for c in display_cols if c in result_df.columns]
                st.dataframe(result_df[available_cols], width='stretch')

                selected = st.selectbox("View full details for:", result_df["voter_id"])
                if selected and selected in voter_lookup:
                    st.json(voter_lookup[selected])
            else:
                st.info("No results found.")
        else:
            st.info("No results found.")

with tab1:
    render_voter_search()

# ═══════════════════════════════════════════════════════════════
# TAB 2 — Duplicate Review
# ═══════════════════════════════════════════════════════════════
def _handle_prev():
    st.session_state.queue_pos = max(0, st.session_state.queue_pos - 1)
    st.session_state.audit_write_error = ""

def _handle_next(max_idx):
    st.session_state.queue_pos = min(max_idx, st.session_state.queue_pos + 1)
    st.session_state.audit_write_error = ""

def _handle_decision(vid_a, vid_b, decision, remaining_count):
    officer = st.session_state.get("officer_name", "").strip()
    if not officer:
        return
    case_id = str(uuid.uuid4())[:8]
    if not database.log_decision(case_id, vid_a, vid_b, decision, officer):
        st.session_state.audit_write_error = (
            "Could not save decision to the audit database (storage may be read-only or unavailable)."
        )
        return
    st.session_state.audit_write_error = ""
    st.session_state.decided_pairs.add((str(vid_a), str(vid_b)))
    st.session_state.decided_pairs.add((str(vid_b), str(vid_a)))
    if st.session_state.queue_pos >= remaining_count - 1:
        st.session_state.queue_pos = max(0, remaining_count - 2)

@fragment_decorator
def render_duplicate_review():
    t_render_start = time.time()
    st.header("Duplicate Review")

    if not results_list:
        st.info("No duplicate candidates found.")
        print(f"[TIMING] Duplicate Review render: {time.time() - t_render_start:.4f}s")
        return

    t_dl_start = time.time()
    decided_pairs = st.session_state.decided_pairs
    counts_by_filter = {}
    for opt_key, opt_pairs in dedup_views.items():
        rev_list = []
        unrev_list = []
        for p in opt_pairs:
            if (str(p[0]), str(p[1])) in decided_pairs or (str(p[1]), str(p[0])) in decided_pairs:
                rev_list.append(p)
            else:
                unrev_list.append(p)
        counts_by_filter[opt_key] = (rev_list, unrev_list)
    print(f"[TIMING] Decision lookup: {time.time() - t_dl_start:.4f}s")

    filter_options = ["all", "definite", "probable"]
    filter_choice = st.radio(
        "Show pairs",
        options=filter_options,
        format_func=lambda opt: f"{FILTER_LABELS[opt]} ({len(counts_by_filter[opt][1])} remaining)",
        horizontal=True,
        key="dedup_filter_radio",
    )
    st.caption(
        "Definite: very likely the same person (usually Purge). "
        "Probable: possible match, check carefully (often Retain)."
    )

    reviewed_in_filter, unreviewed_in_filter = counts_by_filter[filter_choice]
    n_reviewed = len(reviewed_in_filter)
    n_remaining = len(unreviewed_in_filter)
    st.write(f"**{n_reviewed} reviewed / {n_remaining} remaining**")

    if not unreviewed_in_filter:
        st.success("✅ All candidate pairs in this category have been reviewed!")
    else:
        if st.session_state.queue_pos >= n_remaining:
            st.session_state.queue_pos = 0

        pos = st.session_state.queue_pos
        pair = unreviewed_in_filter[pos]
        vid_a, vid_b, score, classification = pair

        st.progress((pos + 1) / n_remaining,
                    text=f"Pair {pos + 1} of {n_remaining} remaining")
        st.subheader(f"Match: {classification.upper()} — Score: {score:.4f}")

        rec_a = voter_lookup.get(vid_a, {})
        rec_b = voter_lookup.get(vid_b, {})

        # Comparison table
        field_specs = [
            ("Voter ID", "voter_id"),
            ("Name", "name"),
            ("Relative Name", "relative_name"),
            ("Relation Type", "relation_type"),
            ("Gender", "gender"),
            ("Age", "age"),
            ("House No", "house_no"),
            ("Address", "address"),
            ("Booth ID", "booth_id"),
            ("AC ID", "ac_id"),
            ("State ID", "state_id"),
            ("EPIC No", "epic_no"),
        ]
        cmp_rows = []
        for label, col_key in field_specs:
            val_a = rec_a.get(col_key, "")
            val_b = rec_b.get(col_key, "")
            match_icon = "✅" if str(val_a).strip().lower() == str(val_b).strip().lower() else "❌"
            cmp_rows.append({
                "Field": label,
                "Record A": str(val_a),
                "Record B": str(val_b),
                "Match": match_icon
            })

        cmp_df = pd.DataFrame(cmp_rows)

        def _tint_diff_rows(row):
            if row["Field"] in HIGHLIGHT_DIFF_FIELDS and row["Match"] == "❌":
                return ["background-color: #fdecea; color: #222222"] * len(row)
            return [""] * len(row)

        table_height = 35 * (len(cmp_df) + 1) + 4
        st.dataframe(
            cmp_df.style.apply(_tint_diff_rows, axis=1),
            width='stretch',
            hide_index=True,
            height=table_height,
        )

        exp = deduplication_engine.explain_pair(rec_a, rec_b)
        why_df = pd.DataFrame([
            {"Component": "Name (40%)", "Score": f"{exp['name']:.4f}", "Contribution": f"{0.40 * exp['name']:.4f}"},
            {"Component": "Relative (30%)", "Score": f"{exp['relative']:.4f}", "Contribution": f"{0.30 * exp['relative']:.4f}"},
            {"Component": "Age (15%)", "Score": f"{exp['age']:.4f}", "Contribution": f"{0.15 * exp['age']:.4f}"},
            {"Component": "Address (15%)", "Score": f"{exp['address']:.4f}", "Contribution": f"{0.15 * exp['address']:.4f}"},
            {"Component": "Total", "Score": f"{exp['total']:.4f}", "Contribution": f"{exp['total']:.4f}"},
        ])
        st.markdown("**Why flagged**")
        st.dataframe(why_df, width='stretch', hide_index=True)

        has_officer = bool(st.session_state.get("officer_name", "").strip())
        if not has_officer:
            st.info("Enter your officer name in the sidebar to enable Retain and Purge.")

        bcol1, bcol2, bcol3, bcol4 = st.columns(4)
        with bcol1:
            st.button(
                "⬅️ Previous",
                key="prev_pair_btn",
                disabled=(pos == 0),
                on_click=_handle_prev,
                width='stretch',
            )
        with bcol2:
            st.button(
                "Skip ➡️",
                key="next_pair_btn",
                disabled=(pos >= n_remaining - 1),
                on_click=_handle_next,
                args=(n_remaining - 1,),
                width='stretch',
            )
        with bcol3:
            st.button(
                "✅ Retain",
                key="retain_btn",
                disabled=not has_officer,
                on_click=_handle_decision,
                args=(vid_a, vid_b, "RETAIN", n_remaining),
                width='stretch',
            )
        with bcol4:
            st.button(
                "🗑️ Purge",
                key="purge_btn",
                disabled=not has_officer,
                on_click=_handle_decision,
                args=(vid_a, vid_b, "PURGE", n_remaining),
                width='stretch',
            )

        if st.session_state.get("audit_write_error"):
            st.error(st.session_state.audit_write_error)

    print(f"[TIMING] Duplicate Review render: {time.time() - t_render_start:.4f}s")

with tab2:
    render_duplicate_review()

# ═══════════════════════════════════════════════════════════════
# TAB 3 — Booth Planner
# ═══════════════════════════════════════════════════════════════
@fragment_decorator
def render_booth_planner():
    st.header("Booth Planner")

    booth_stats = get_booth_stats_cached(df).sort_values("voter_count", ascending=False).copy()

    st.subheader("Booth Sizes")
    booth_stats["label"] = (booth_stats["state_id"].astype(str) + "-" +
                            booth_stats["ac_id"].astype(str) + "-" +
                            booth_stats["booth_id"].astype(str))
    chart_data = booth_stats.set_index("label")["voter_count"]
    st.bar_chart(chart_data)

    st.subheader(f"Overloaded Booths (>{1200}) — {len(overloaded)} found")
    if not overloaded.empty:
        st.dataframe(overloaded, width='stretch')
    else:
        st.info("No overloaded booths.")

    st.subheader("Split Families (excluding injected duplicates)")
    if not split_fams.empty:
        st.write(f"**{n_split} families** have members in different booths")
        selected_fam = st.selectbox("Inspect family:",
                                    split_fams["family_id"].unique()[:50])
        if selected_fam:
            fam_members = split_fams[split_fams["family_id"] == selected_fam]
            st.dataframe(fam_members[["voter_id", "name", "booth_id", "address"]],
                         width='stretch')
    else:
        st.info("No split families detected.")

    st.subheader("Rebalancing suggestions")
    capacity_val = st.slider("Booth capacity limit:", min_value=800, max_value=1500, value=1200, step=50)

    exc_tuple = tuple(sorted(exclude_ids)) if exclude_ids else None
    moves_least, counts_least = compute_rebalancing(df, capacity_val, exc_tuple, strategy="least_disruption")
    moves_fewest, counts_fewest = compute_rebalancing(df, capacity_val, exc_tuple, strategy="fewest_moves")

    strategy_labels = {
        "least_disruption": f"Least disruption (smallest households first) — {len(moves_least)} moves",
        "fewest_moves": f"Fewest moves (largest households first) — {len(moves_fewest)} moves",
    }
    strategy_choice = st.radio(
        "Strategy",
        options=["least_disruption", "fewest_moves"],
        format_func=lambda opt: strategy_labels[opt],
        horizontal=True,
        key="rebalance_strategy_radio",
    )

    moves_df, counts_df = (
        (moves_least, counts_least) if strategy_choice == "least_disruption" else (moves_fewest, counts_fewest)
    )

    if not moves_df.empty:
        st.write(f"**{len(moves_df)} household moves suggested** to bring all booths at or below {capacity_val} capacity.")

        moves_summary = (
            moves_df.groupby(["state_id", "ac_id", "from_booth", "to_booth"], as_index=False)
            .agg(households_moved=("family_id", "count"), voters_moved=("members", "sum"))
        )
        moves_summary["From Booth"] = (
            moves_summary["state_id"].astype(str) + "-" +
            moves_summary["ac_id"].astype(str) + "-" +
            moves_summary["from_booth"].astype(str)
        )
        moves_summary["To Booth"] = (
            moves_summary["state_id"].astype(str) + "-" +
            moves_summary["ac_id"].astype(str) + "-" +
            moves_summary["to_booth"].astype(str)
        )
        moves_summary["Route"] = moves_summary["From Booth"] + " to " + moves_summary["To Booth"]
        summary_display = moves_summary[["Route", "From Booth", "To Booth", "households_moved", "voters_moved"]].rename(
            columns={"households_moved": "Households Moved", "voters_moved": "Voters Moved"}
        )
        st.markdown("#### Moves Summary by Booth")
        st.dataframe(summary_display, width='stretch', hide_index=True)

        with st.expander("Show all suggested moves"):
            st.dataframe(moves_df, width='stretch', hide_index=True)

        csv_moves = moves_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Suggested Moves (CSV)",
            data=csv_moves,
            file_name=f"rebalancing_moves_{capacity_val}_{strategy_choice}.csv",
            mime="text/csv",
            key="download_moves_csv"
        )

        st.markdown("#### Before vs After Voter Counts (Affected Booths)")
        affected = counts_df[counts_df['before_count'] != counts_df['after_count']].copy()
        if not affected.empty:
            affected["Booth"] = (
                affected["state_id"].astype(str) + "-" +
                affected["ac_id"].astype(str) + "-" +
                affected["booth_id"].astype(str)
            )
            affected_long = affected.melt(
                id_vars=["Booth"],
                value_vars=["before_count", "after_count"],
                var_name="Stage",
                value_name="Voters",
            )
            affected_long["Stage"] = affected_long["Stage"].map({
                "before_count": "Before",
                "after_count": "After",
            })
            before_after_chart = (
                alt.Chart(affected_long)
                .mark_bar()
                .encode(
                    x=alt.X("Booth:N", title="Booth"),
                    y=alt.Y("Voters:Q", title="Voters", scale=alt.Scale(domainMin=0), stack=None),
                    xOffset="Stage:N",
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(domain=["Before", "After"], range=["#6C8EBF", "#1F3A5F"]),
                        title="Stage",
                    ),
                    tooltip=["Booth:N", "Stage:N", "Voters:Q"],
                )
            )
            st.altair_chart(before_after_chart, width='stretch')
    else:
        st.info(f"No booths exceed the {capacity_val} voter capacity threshold.")

with tab3:
    render_booth_planner()

# ═══════════════════════════════════════════════════════════════
# TAB 4 — Insights and Audit
# ═══════════════════════════════════════════════════════════════
@fragment_decorator
def render_insights_and_audit():
    t_insights_start = time.time()
    st.header("Insights and Audit")

    if gt_df is not None and not gt_df.empty:
        metrics_cache = load_metrics_cache(len(df), expected_seed=DEFAULT_SEED)
        if metrics_cache is None:
            st.warning("Precomputed metrics cache (`warehouse/metrics_cache.json`) is missing or stale.")
            if st.button("Compute metrics now (about 1-2 minutes)", key="compute_metrics_btn"):
                with st.spinner("Computing IR and deduplication metrics..."):
                    metrics_cache = compute_and_save_metrics(index, df, gt_df, results_list, seed=DEFAULT_SEED)

        if metrics_cache is not None:
            df_std, df_lso = format_ir_tables(metrics_cache["ir_table_1"], metrics_cache["ir_table_2"])
            dedup_df = format_dedup_table(metrics_cache["dedup_whole"])

            st.subheader("Information Retrieval Metrics")
            st.markdown("#### Table 1: Standard Relevance (Both Records in Pair Relevant)")
            st.dataframe(df_std, width='stretch')

            st.markdown("#### Table 2: Leave-Self-Out Evaluation (Self Excluded; Original Only)")
            st.dataframe(df_lso, width='stretch')

            st.subheader("Deduplication Metrics")
            st.caption("Whole roll, thresholds 0.85 / 0.72")
            st.dataframe(dedup_df, width='stretch')

            with st.expander("How to read these metrics"):
                st.markdown(
                    "- **Hit@1**: Fraction of queries whose top-1 result is a relevant voter record.\n"
                    "- **Hit@5**: Fraction of queries with at least one relevant voter record in the top 5.\n"
                    "- **P@5**: Average fraction of relevant records among the top 5 retrieved results.\n"
                    "- **MRR**: Mean Reciprocal Rank (`1 / rank` of the first relevant result, averaged over queries).\n"
                    "- **MAP**: Mean Average Precision across all relevant results per query.\n"
                    "- **Precision**: Share of predicted duplicate pairs that are true duplicates.\n"
                    "- **Recall**: Share of true duplicate pairs that were detected.\n"
                    "- **F1**: Harmonic mean of Precision and Recall."
                )
    else:
        st.warning("No ground truth available. Run pipeline to generate.")

    st.subheader("Audit Log")
    try:
        logs = database.get_all_decisions()
        if logs:
            log_df = pd.DataFrame(logs)
            log_df["record_a"] = log_df["record_a"].apply(_parse_record_id)
            log_df["record_b"] = log_df["record_b"].apply(_parse_record_id)

            acol1, acol2 = st.columns(2)
            with acol1:
                st.markdown("#### Retain vs Purge Decisions")
                dec_counts = (
                    log_df["decision"]
                    .value_counts()
                    .reindex(["RETAIN", "PURGE"], fill_value=0)
                    .reset_index()
                )
                dec_counts.columns = ["Decision", "Count"]
                dec_chart = (
                    alt.Chart(dec_counts)
                    .mark_bar()
                    .encode(
                        x=alt.X("Decision:N", sort=["RETAIN", "PURGE"], title="Decision"),
                        y=alt.Y("Count:Q", title="Count", scale=alt.Scale(domainMin=0)),
                        color=alt.Color(
                            "Decision:N",
                            scale=alt.Scale(domain=["RETAIN", "PURGE"], range=["#2E7D32", "#C62828"]),
                            legend=None,
                        ),
                        tooltip=["Decision:N", "Count:Q"],
                    )
                )
                st.altair_chart(dec_chart, width='stretch')
            with acol2:
                st.markdown("#### Decisions per Officer")
                clean_officer = log_df["officer"].astype(str).str.strip()
                officer_key = clean_officer.str.lower()
                display_names = clean_officer.groupby(officer_key).first()

                temp_df = pd.DataFrame({
                    "_officer_key": officer_key,
                    "decision": log_df["decision"],
                })
                officer_summary = (
                    temp_df.groupby(["_officer_key", "decision"])
                    .size()
                    .unstack(fill_value=0)
                )
                for col in ("RETAIN", "PURGE"):
                    if col not in officer_summary.columns:
                        officer_summary[col] = 0
                officer_summary["Total"] = officer_summary["RETAIN"] + officer_summary["PURGE"]
                officer_summary["Officer"] = officer_summary.index.map(display_names)
                officer_summary = officer_summary[["Officer", "RETAIN", "PURGE", "Total"]].reset_index(drop=True)
                officer_summary.columns = ["Officer", "Retain", "Purge", "Total"]
                st.dataframe(officer_summary, width='stretch', hide_index=True)

            st.markdown("#### Full Decision History")
            st.dataframe(log_df, width='stretch', hide_index=True)
        else:
            log_df = pd.DataFrame(columns=["case_id", "record_a", "record_b", "decision", "officer", "timestamp"])
            st.info("No decisions logged yet.")

        st.download_button(
            label="📥 Download Audit Log (CSV)",
            data=log_df.to_csv(index=False).encode('utf-8'),
            file_name="rollguard_audit_log.csv",
            mime="text/csv",
            key="download_audit_csv"
        )
    except Exception:
        st.info("No audit database found.")

    print(f"[TIMING] Insights tab: {time.time() - t_insights_start:.4f}s")

with tab4:
    render_insights_and_audit()

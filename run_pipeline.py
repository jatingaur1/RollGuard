"""
run_pipeline.py
End-to-end pipeline runner for RollGuard.
Generates data, writes to lakehouse, builds index, runs dedup,
evaluates IR + dedup, and prints all real measured metrics.
"""
import argparse
import json
import time
import os
import numpy as np

from rollguard import data_generator
from rollguard import hdfs_lake
from rollguard import inverted_index
from rollguard import bm25_ranker
from rollguard import deduplication_engine
from rollguard import booth_rebalancer
from rollguard import evaluator
from rollguard import database


def main():
    parser = argparse.ArgumentParser(description="RollGuard Pipeline Runner")
    parser.add_argument("--scale", type=int, default=12000,
                        help="Number of base voters to generate")
    args = parser.parse_args()

    scale = args.scale
    seed = 42
    n_duplicates = max(1, int(scale * 350 / 12000))

    print("=" * 60)
    print("          RollGuard Pipeline Results")
    print("=" * 60)

    # ── Step 1: Data Generation ──────────────────────────────────
    print("\n[1/6] Generating synthetic data ...")
    t0 = time.time()
    df, gt_df = data_generator.generate_data(
        n_voters=scale, n_duplicates=n_duplicates, seed=seed
    )
    gen_time = time.time() - t0

    # Save ground truth
    os.makedirs("warehouse", exist_ok=True)
    gt_df.to_csv("warehouse/ground_truth.csv", index=False)

    print(f"\n  Data Generation:")
    print(f"    Total voters:        {len(df)}")
    print(f"    Ground truth pairs:  {len(gt_df)}")
    print(f"    Generation time:     {gen_time:.2f}s")

    # ── Step 2: Write to Lakehouse ───────────────────────────────
    print("\n[2/6] Writing to lakehouse (Parquet + JSON) ...")
    t0 = time.time()
    hdfs_lake.write_to_lake(df, "warehouse")
    lake_time = time.time() - t0
    print(f"    Lakehouse write time: {lake_time:.2f}s")

    # ── Step 3: Read back all data ───────────────────────────────
    print("\n[3/6] Reading back from lakehouse ...")
    df_loaded = hdfs_lake.read_all("warehouse")
    print(f"    Records loaded:      {len(df_loaded)}")

    # ── Step 4: Build Inverted Index ─────────────────────────────
    print("\n[4/6] Building inverted index ...")
    t0 = time.time()
    index = inverted_index.build_index(df_loaded)
    idx_time = time.time() - t0
    print(f"    Index build time:    {idx_time:.2f}s")
    print(f"    Documents indexed:   {index.doc_count}")

    # ── Step 5: Run Deduplication ────────────────────────────────
    print("\n[5/6] Running deduplication (MapReduce-style blocking) ...")
    t0 = time.time()
    dedup_results, dedup_stats = deduplication_engine.run_dedup(df_loaded)
    dedup_time = time.time() - t0

    print(f"\n  Deduplication:")
    print(f"    Dedup time:          {dedup_time:.2f}s")
    print(f"    Pairs compared:      {dedup_stats['comparisons_made']:,}"
          f"  (vs brute force {dedup_stats['brute_force_comparisons']:,})")
    print(f"    Comparisons avoided: {dedup_stats['percentage_avoided']:.3f}%")
    print(f"    Definite matches:    {dedup_stats['definite_matches']}")
    print(f"    Probable matches:    {dedup_stats['probable_matches']}")

    # 50/50 evaluation split of ground-truth pairs
    all_gt_pairs = [
        tuple(sorted([r['original_voter_id'], r['duplicate_voter_id']]))
        for _, r in gt_df.iterrows()
    ]
    np.random.seed(42)
    indices = np.random.permutation(len(all_gt_pairs))
    half = len(all_gt_pairs) // 2
    heldout_gt = set(all_gt_pairs[i] for i in indices[half:])

    # Dedup evaluation strictly on the held-out split
    dedup_eval_heldout = evaluator.evaluate_dedup(dedup_results, gt_df, eval_gt_pairs=heldout_gt)
    def_metrics = dedup_eval_heldout['Definite']
    all_metrics = dedup_eval_heldout['Definite+Probable']

    print(f"\n    Dedup Metrics (Evaluation subset: 50% of true pairs; thresholds 0.85/0.72 are fixed, not tuned):")
    print(f"      Definite only (score >= 0.85):")
    print(f"        Predicted pairs: {def_metrics['predicted_count']}")
    print(f"        True Positives:  {def_metrics['TP']}")
    print(f"        False Positives: {def_metrics['FP']}")
    print(f"        Check (TP + FP): {def_metrics['TP'] + def_metrics['FP']} == {def_metrics['predicted_count']} (Match: {def_metrics['TP'] + def_metrics['FP'] == def_metrics['predicted_count']})")
    print(f"        Precision:       {def_metrics['Precision']:.4f}")
    print(f"        Recall:          {def_metrics['Recall']:.4f}")
    print(f"        F1:              {def_metrics['F1']:.4f}")
    print(f"      Definite + Probable (score >= 0.72):")
    print(f"        Predicted pairs: {all_metrics['predicted_count']}")
    print(f"        True Positives:  {all_metrics['TP']}")
    print(f"        False Positives: {all_metrics['FP']}")
    print(f"        Check (TP + FP): {all_metrics['TP'] + all_metrics['FP']} == {all_metrics['predicted_count']} (Match: {all_metrics['TP'] + all_metrics['FP'] == all_metrics['predicted_count']})")
    print(f"        Precision:       {all_metrics['Precision']:.4f}")
    print(f"        Recall:          {all_metrics['Recall']:.4f}")
    print(f"        F1:              {all_metrics['F1']:.4f}")

    # Inspect 10 false positive pairs on held-out split
    voter_map = {row['voter_id']: row for _, row in df_loaded.iterrows()}
    fp_list = sorted(list(def_metrics['fp_pairs']))[:10]
    
    print(f"\n    Sample of 10 False-Positive Pairs (Definite classification, non-GT):")
    for i, (v1_id, v2_id) in enumerate(fp_list, 1):
        r1 = voter_map[v1_id]
        r2 = voter_map[v2_id]
        
        # Analyze likely reason
        same_surname = (str(r1['name']).split()[-1] == str(r2['name']).split()[-1])
        same_first = (str(r1['name']).split()[0] == str(r2['name']).split()[0])
        same_house = (str(r1['house_no']) == str(r2['house_no']))
        same_addr = (str(r1['address']) == str(r2['address']))
        same_rel = (str(r1['relative_name']) == str(r2['relative_name']))
        same_booth = (r1['booth_id'] == r2['booth_id'])
        
        if same_house and same_addr and same_rel and not same_first:
            reason = "Family members/siblings (shared house, relative & surname, similar age)"
        elif same_first and same_surname and not same_house:
            reason = "Namesakes in community (coincidental exact same name & similar age)"
        elif same_rel and same_surname:
            reason = "Household relatives with shared parent/spouse & close age"
        else:
            reason = "High phonetic and demographic overlap (similar names, age band & gender)"
            
        print(f"      [{i:2d}] Record 1: {r1['voter_id']} | {r1['name']} | Rel: {r1['relative_name']} | Age: {r1['age']} | House: {r1['house_no']}, {r1['address']} | Booth: {r1['booth_id']}")
        print(f"           Record 2: {r2['voter_id']} | {r2['name']} | Rel: {r2['relative_name']} | Age: {r2['age']} | House: {r2['house_no']}, {r2['address']} | Booth: {r2['booth_id']}")
        print(f"           Likely Reason: {reason}")

    # ── Step 6: Information Retrieval Evaluation ─────────────────
    print("\n[6/6] Evaluating IR performance ...")

    # Table 1: Standard Evaluation (both records of pair relevant)
    comp_standard = evaluator.compare_bm25_vs_baseline(index, df_loaded, gt_df, exclude_self=False)
    print(f"\n  TABLE 1: Standard Relevance (Both Duplicate & Original Partner Count as Relevant)")
    header = f"  {'Query Set':<22} | {'Method':<10} | {'Hit@1':<8} | {'Hit@5':<8} | {'P@5':<8} | {'MRR':<8} | {'MAP':<8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for q_set in ['Name only', 'Name + Relative', 'Name + Rel + House']:
        m_bm25 = comp_standard[q_set]['BM25']
        m_base = comp_standard[q_set]['Baseline']
        print(f"  {q_set:<22} | {'BM25':<10} | {m_bm25['Hit@1']:<8.4f} | {m_bm25['Hit@5']:<8.4f} | {m_bm25['P@5']:<8.4f} | {m_bm25['MRR']:<8.4f} | {m_bm25['MAP']:<8.4f}")
        print(f"  {q_set:<22} | {'Baseline':<10} | {m_base['Hit@1']:<8.4f} | {m_base['Hit@5']:<8.4f} | {m_base['P@5']:<8.4f} | {m_base['MRR']:<8.4f} | {m_base['MAP']:<8.4f}")
        print("  " + "-" * (len(header) - 2))

    # Table 2: Leave-Self-Out Evaluation (querying record excluded, only original partner relevant)
    comp_lso = evaluator.compare_bm25_vs_baseline(index, df_loaded, gt_df, exclude_self=True)
    print(f"\n  TABLE 2: Leave-Self-Out Evaluation (Self Excluded; Only Original Partner Relevant)")
    header_lso = f"  {'Query Set':<22} | {'Method':<10} | {'Hit@1':<8} | {'Hit@5':<8} | {'MRR':<8} | {'MAP':<8}"
    print(header_lso)
    print("  " + "-" * (len(header_lso) - 2))
    for q_set in ['Name only', 'Name + Relative', 'Name + Rel + House']:
        m_bm25 = comp_lso[q_set]['BM25']
        m_base = comp_lso[q_set]['Baseline']
        print(f"  {q_set:<22} | {'BM25':<10} | {m_bm25['Hit@1']:<8.4f} | {m_bm25['Hit@5']:<8.4f} | {m_bm25['MRR']:<8.4f} | {m_bm25['MAP']:<8.4f}")
        print(f"  {q_set:<22} | {'Baseline':<10} | {m_base['Hit@1']:<8.4f} | {m_base['Hit@5']:<8.4f} | {m_base['MRR']:<8.4f} | {m_base['MAP']:<8.4f}")
        print("  " + "-" * (len(header_lso) - 2))

    # ── Booth Management ─────────────────────────────────────────
    overloaded = booth_rebalancer.get_overloaded_booths(df_loaded)
    split_fams = booth_rebalancer.get_split_families(df_loaded, exclude_ids=set(gt_df["duplicate_voter_id"]))
    n_split_families = split_fams['family_id'].nunique() if not split_fams.empty else 0

    print(f"\n  Booth Management:")
    print(f"    Overloaded booths (>1200): {len(overloaded)}")
    if not overloaded.empty:
        for _, row in overloaded.iterrows():
            print(f"      State {int(row['state_id'])}, AC {int(row['ac_id'])}, "
                  f"Booth {int(row['booth_id'])}: {int(row['voter_count'])} voters")
    print(f"    Split families (excluding injected duplicates): {n_split_families}")

    # ── Initialize audit DB ──────────────────────────────────────
    database.init_db()

    # ── Save precomputed metrics cache ───────────────────────────
    dedup_eval_whole = evaluator.evaluate_dedup(dedup_results, gt_df)
    metrics_cache = {
        "fingerprint": {
            "row_count": int(len(df_loaded)),
            "seed": seed,
        },
        "ir_table_1": comp_standard,
        "ir_table_2": comp_lso,
        "dedup_whole": {
            level: {
                "Precision": float(dedup_eval_whole[level]["Precision"]),
                "Recall": float(dedup_eval_whole[level]["Recall"]),
                "F1": float(dedup_eval_whole[level]["F1"]),
                "TP": int(dedup_eval_whole[level]["TP"]),
                "FP": int(dedup_eval_whole[level]["FP"]),
                "FN": int(dedup_eval_whole[level]["FN"]),
                "predicted_count": int(dedup_eval_whole[level]["predicted_count"]),
            }
            for level in ("Definite", "Definite+Probable")
        },
    }
    cache_path = os.path.join("warehouse", "metrics_cache.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(metrics_cache, f, indent=2)

    print("\n" + "=" * 60)
    print("Pipeline complete. Run 'streamlit run app.py' for dashboard.")
    print("=" * 60)


if __name__ == '__main__':
    main()

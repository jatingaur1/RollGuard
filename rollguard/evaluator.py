import numpy as np
from .bm25_ranker import rank, substring_search_baseline

# RELEVANCE DEFINITION:
# Standard: A query built from a duplicate record counts BOTH records of the true pair
# (the original voter record AND the duplicate record) as relevant, because
# they represent the exact same person.
#
# Leave-Self-Out: For queries built from a duplicate record, the querying duplicate record
# itself is excluded from the retrieved ranking, and ONLY the original partner record
# is counted as relevant.

def compute_ir_metrics(queries, df, search_fn, exclude_self=False):
    """
    Computes Hit@1, Hit@5 (success rate), strict Precision@5, MRR, and MAP.
    Each item in `queries` is a tuple: (query_text, relevant_id_set, self_id).
    If exclude_self is True, self_id is stripped from search_fn results before scoring.
    """
    hit1_sum = 0
    hit5_sum = 0
    strict_p5_sum = 0
    mrr_sum = 0
    ap_sum = 0
    
    n = len(queries)
    if n == 0:
        return {'Hit@1': 0.0, 'Hit@5': 0.0, 'P@5': 0.0, 'MRR': 0.0, 'MAP': 0.0}
        
    for item in queries:
        if len(item) == 3:
            q, relevant_ids, self_id = item
        else:
            q, relevant_ids = item
            self_id = None
            
        results = search_fn(q, df)
        retrieved_ids = [r[0] for r in results]
        
        if exclude_self and self_id is not None:
            retrieved_ids = [doc_id for doc_id in retrieved_ids if doc_id != self_id]
        
        # Hit@1
        if retrieved_ids and retrieved_ids[0] in relevant_ids:
            hit1_sum += 1
            
        # Top 5 analysis
        top5 = retrieved_ids[:5]
        rel_in_top5 = sum(1 for doc_id in top5 if doc_id in relevant_ids)
        if rel_in_top5 > 0:
            hit5_sum += 1
        strict_p5_sum += (rel_in_top5 / 5.0)
        
        # MRR (first relevant rank)
        first_rel_rank = None
        for idx, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                first_rel_rank = idx + 1
                break
        if first_rel_rank is not None:
            mrr_sum += (1.0 / first_rel_rank)
            
        # AP (Average Precision)
        hits = 0
        prec_sum = 0.0
        for idx, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                hits += 1
                prec_sum += (hits / (idx + 1))
        total_rel = len(relevant_ids) if len(relevant_ids) > 0 else 1
        ap = prec_sum / total_rel
        ap_sum += ap
        
    return {
        'Hit@1': hit1_sum / n,
        'Hit@5': hit5_sum / n,
        'P@5': strict_p5_sum / n,
        'MRR': mrr_sum / n,
        'MAP': ap_sum / n
    }

def compare_bm25_vs_baseline(index, df, ground_truth_df, exclude_self=False):
    """
    Generates three benchmark query sets:
    1. Name only
    2. Name + Relative Name
    3. Name + Relative Name + House No
    Evaluates both BM25 and Substring Baseline on all 3 sets.
    """
    query_sets = {
        'Name only': [],
        'Name + Relative': [],
        'Name + Rel + House': []
    }
    
    voter_map = {row['voter_id']: row for _, row in df.iterrows()}
    
    for _, row in ground_truth_df.iterrows():
        orig_id = row['original_voter_id']
        dup_id = row['duplicate_voter_id']
        
        if dup_id in voter_map:
            dup_rec = voter_map[dup_id]
            if exclude_self:
                relevant_ids = {orig_id}
            else:
                relevant_ids = {orig_id, dup_id}
            
            q_name = str(dup_rec.get('name', '')).strip()
            q_rel = str(dup_rec.get('relative_name', '')).strip()
            q_house = str(dup_rec.get('house_no', '')).strip()
            
            query_sets['Name only'].append((q_name, relevant_ids, dup_id))
            query_sets['Name + Relative'].append((f"{q_name} {q_rel}".strip(), relevant_ids, dup_id))
            query_sets['Name + Rel + House'].append((f"{q_name} {q_rel} {q_house}".strip(), relevant_ids, dup_id))
            
    results = {}
    for q_name, q_list in query_sets.items():
        bm25_fn = lambda q, d: rank(q, index, top_k=15)
        baseline_fn = lambda q, d: substring_search_baseline(q, d, top_k=15)
        
        results[q_name] = {
            'BM25': compute_ir_metrics(q_list, df, bm25_fn, exclude_self=exclude_self),
            'Baseline': compute_ir_metrics(q_list, df, baseline_fn, exclude_self=exclude_self)
        }
        
    return results

def evaluate_ir(index, df, ground_truth_df):
    """Single-set evaluation compatibility function."""
    res = compare_bm25_vs_baseline(index, df, ground_truth_df, exclude_self=False)
    return res['Name only']['BM25']

def evaluate_dedup(dedup_results, ground_truth_df, eval_gt_pairs=None):
    """
    Evaluate deduplication precision, recall, and F1.
    If eval_gt_pairs is provided (e.g. held-out test split), computes metrics
    specifically against that held-out split.
    """
    if eval_gt_pairs is not None:
        target_gt = set(eval_gt_pairs)
    else:
        target_gt = set()
        for _, row in ground_truth_df.iterrows():
            p = tuple(sorted([row['original_voter_id'], row['duplicate_voter_id']]))
            target_gt.add(p)
            
    # When evaluating a held-out split, restrict predictions to pairs
    # where at least one record belongs to the held-out ground truth pairs.
    heldout_voters = set()
    if eval_gt_pairs is not None:
        for v1, v2 in target_gt:
            heldout_voters.add(v1)
            heldout_voters.add(v2)

    def compute_for_threshold(results_subset):
        pred_pairs = set()
        for r in results_subset:
            if isinstance(r, (list, tuple)):
                p = tuple(sorted([r[0], r[1]]))
            elif isinstance(r, dict):
                p = tuple(sorted([r['voter_id_1'], r['voter_id_2']]))
            else:
                continue
                
            if eval_gt_pairs is not None:
                if p[0] in heldout_voters or p[1] in heldout_voters:
                    pred_pairs.add(p)
            else:
                pred_pairs.add(p)
                
        tp_pairs = pred_pairs.intersection(target_gt)
        tp = len(tp_pairs)
        fp_pairs = pred_pairs - target_gt
        fp = len(fp_pairs)
        fn_pairs = target_gt - pred_pairs
        fn = len(fn_pairs)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'Precision': precision, 'Recall': recall, 'F1': f1,
            'TP': tp, 'FP': fp, 'FN': fn,
            'predicted_count': len(pred_pairs),
            'fp_pairs': fp_pairs
        }
        
    definite_results = [r for r in dedup_results if (r[3] if isinstance(r, (list, tuple)) else r['classification']) == 'definite']
    
    return {
        'Definite': compute_for_threshold(definite_results),
        'Definite+Probable': compute_for_threshold(dedup_results)
    }

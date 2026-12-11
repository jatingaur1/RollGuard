import pandas as pd
from rapidfuzz.distance import JaroWinkler
from .phonetics import double_metaphone
from collections import defaultdict
import itertools

def parse_name(name):
    parts = str(name).strip().split()
    first = parts[0] if parts else ''
    last = ' '.join(parts[1:]) if len(parts) > 1 else ''
    return first, last

def get_blocking_key(row):
    """
    Primary blocking key:
    phonetic(first name) + phonetic(relative first name) + gender + 5-year age band.
    """
    fn = str(row.get('name', '')).strip().split()[0] if row.get('name') else ''
    rn = str(row.get('relative_name', '')).strip().split()[0] if row.get('relative_name') else ''
    
    p_fn, _ = double_metaphone(fn)
    p_rn, _ = double_metaphone(rn)
    
    try:
        age_band = int(row.get('age', 0)) // 5
    except:
        age_band = 0
        
    gender = str(row.get('gender', ''))[:1].upper()
    return f"{p_fn}_{p_rn}_{gender}_{age_band}"

def get_blocking_keys(row):
    """
    Multi-pass blocking keys to ensure high recall across 5-year boundaries and initial abbreviations.
    Pass 1: phonetic(first) + phonetic(relative_first) + gender + 5yr age band (with boundary overlap)
    Pass 2: phonetic(surname) + phonetic(relative_first) + gender + 5yr age band (captures initials like R. Kumar)
    """
    fn, ln = parse_name(row.get('name', ''))
    rn, _ = parse_name(row.get('relative_name', ''))
    
    f_meta, _ = double_metaphone(fn)
    r_meta, _ = double_metaphone(rn)
    l_meta, _ = double_metaphone(ln)
    
    try:
        age = int(row.get('age', 0))
    except:
        age = 0
        
    band1 = age // 5
    band2 = (age - 2) // 5  # Overlap band to bridge age changes crossing 5-year boundaries
    gender = str(row.get('gender', ''))[:1].upper()
    
    keys = set()
    # Pass 1: Primary key
    keys.add(f"P1_{f_meta}_{r_meta}_{gender}_{band1}")
    if band2 != band1:
        keys.add(f"P1_{f_meta}_{r_meta}_{gender}_{band2}")
        
    # Pass 2: Fallback key using surname + relative first name (for name initials like 'R. Kumar')
    if l_meta:
        keys.add(f"P2_{l_meta}_{r_meta}_{gender}_{band1}")
        if band2 != band1:
            keys.add(f"P2_{l_meta}_{r_meta}_{gender}_{band2}")
            
    return keys

def explain_pair(r1, r2):
    """
    Compute component similarity scores (name, relative, age, address) and
    weighted total for a pair of voter records:
    - Hard rejection on gender mismatch or age difference > 3.
    - Separate comparison of first name and surname (prevents surname inflation).
    - Requirement of high first-name similarity.
    - Address and relation type as supporting evidence only.
    - Weighted sum: name 0.40, relative 0.30, age 0.15, house/address 0.15.
    """
    zero_result = {"name": 0.0, "relative": 0.0, "age": 0.0, "address": 0.0, "total": 0.0}

    # 1. Hard rejection rules
    g1 = str(r1.get('gender', ''))[:1].upper()
    g2 = str(r2.get('gender', ''))[:1].upper()
    if g1 and g2 and g1 != g2:
        return zero_result

    try:
        age1 = float(r1.get('age', 0))
        age2 = float(r2.get('age', 0))
        age_diff = abs(age1 - age2)
        if age_diff > 3.0:
            return zero_result
    except Exception:
        return zero_result

    f1, l1 = parse_name(r1.get('name', ''))
    f2, l2 = parse_name(r2.get('name', ''))

    # Surname similarity (handles abbreviations like Kumar vs Kr. via phonetics)
    pl1, _ = double_metaphone(l1)
    pl2, _ = double_metaphone(l2)
    if pl1 and pl2 and pl1 == pl2:
        s_last = 0.90
    else:
        s_last = JaroWinkler.normalized_similarity(l1.lower(), l2.lower()) if (l1 and l2) else (1.0 if not l1 and not l2 else 0.5)

    if l1 and l2 and s_last < 0.65:
        return zero_result

    # 2. First name similarity (handles initials like R. vs Rajesh)
    if (len(f1) <= 2 and f1.rstrip('.').upper() == f2[:1].upper()) or \
       (len(f2) <= 2 and f2.rstrip('.').upper() == f1[:1].upper()):
        s_first = 0.90
    else:
        s_first = JaroWinkler.normalized_similarity(f1.lower(), f2.lower())

    if s_first < 0.70:
        return zero_result

    s_name = 0.60 * s_first + 0.40 * s_last

    # 3. Relative name similarity
    rf1, rl1 = parse_name(r1.get('relative_name', ''))
    rf2, rl2 = parse_name(r2.get('relative_name', ''))
    s_rel_first = JaroWinkler.normalized_similarity(rf1.lower(), rf2.lower()) if (rf1 and rf2) else 0.5

    prl1, _ = double_metaphone(rl1)
    prl2, _ = double_metaphone(rl2)
    if prl1 and prl2 and prl1 == prl2:
        s_rel_last = 0.90
    else:
        s_rel_last = JaroWinkler.normalized_similarity(rl1.lower(), rl2.lower()) if (rl1 and rl2) else (1.0 if not rl1 and not rl2 else 0.5)

    s_rel = 0.60 * s_rel_first + 0.40 * s_rel_last

    # 4. Age score
    s_age = max(0.0, 1.0 - (age_diff / 5.0))

    # 5. House / address and relation type (supporting evidence only)
    addr1 = str(r1.get('house_no', '')) + " " + str(r1.get('address', ''))
    addr2 = str(r2.get('house_no', '')) + " " + str(r2.get('address', ''))
    s_addr_raw = JaroWinkler.normalized_similarity(addr1.lower(), addr2.lower())

    rt1 = str(r1.get('relation_type', '')).upper()
    rt2 = str(r2.get('relation_type', '')).upper()
    s_rtype = 1.0 if (rt1 and rt1 == rt2) else 0.5
    s_addr = 0.75 * s_addr_raw + 0.25 * s_rtype

    # Weighted sum: name 0.40, relative 0.30, age 0.15, house/address 0.15
    score = (0.40 * s_name +
             0.30 * s_rel +
             0.15 * s_age +
             0.15 * s_addr)
    return {
        "name": s_name,
        "relative": s_rel,
        "age": s_age,
        "address": s_addr,
        "total": score,
    }


def compare_pair(r1, r2):
    """Return weighted similarity total from explain_pair."""
    return explain_pair(r1, r2)["total"]

def run_dedup(df, definite_threshold=0.85, probable_threshold=0.72):
    blocks = defaultdict(list)
    for i, row in df.iterrows():
        for bk in get_blocking_keys(row):
            blocks[bk].append(row)
            
    results = []
    comparisons = 0
    candidate_pairs = {}
    
    # Reduction: group by key and collect unique pairs
    for bk, group in blocks.items():
        n = len(group)
        if n > 1:
            for r1, r2 in itertools.combinations(group, 2):
                p = tuple(sorted([r1['voter_id'], r2['voter_id']]))
                if p not in candidate_pairs:
                    candidate_pairs[p] = (r1, r2)
                    
    for p, (r1, r2) in candidate_pairs.items():
        comparisons += 1
        score = compare_pair(r1, r2)
        if score >= definite_threshold:
            results.append((r1['voter_id'], r2['voter_id'], score, 'definite'))
        elif score >= probable_threshold:
            results.append((r1['voter_id'], r2['voter_id'], score, 'probable'))
            
    total_records = len(df)
    brute_force_comparisons = total_records * (total_records - 1) // 2
    saved = 100 * (1 - comparisons / max(1, brute_force_comparisons))
    
    stats = {
        'comparisons_made': comparisons,
        'brute_force_comparisons': brute_force_comparisons,
        'percentage_avoided': saved,
        'definite_matches': len([r for r in results if r[3] == 'definite']),
        'probable_matches': len([r for r in results if r[3] == 'probable'])
    }
    
    return results, stats

import math
from collections import defaultdict
from .inverted_index import tokenize, search
from .phonetics import double_metaphone

MOHAMMAD_VARIANTS = {"mohd", "md", "muhd", "mohammad", "muhammad", "mohamed", "mohammed"}
CANONICAL_MOHAMMAD = "mohammad"

def normalize_query_token(t):
    """Normalize spelling variants of common names."""
    if t.lower() in MOHAMMAD_VARIANTS:
        return CANONICAL_MOHAMMAD
    return t.lower()

def rank(query_str, index, top_k=10):
    k1 = 1.5
    b = 0.75
    field_weights = {'name': 2.0, 'relative_name': 1.5, 'epic_no': 3.0, 'house_no': 1.0}
    
    tokens = tokenize(query_str)
    expanded_tokens = []
    initial_tokens = []
    
    for t in tokens:
        # Check if single letter initial
        t_clean = t.rstrip('.')
        if len(t_clean) == 1 and t_clean.isalpha():
            initial_tokens.append(t_clean.lower())
        else:
            norm_t = normalize_query_token(t_clean)
            expanded_tokens.append(norm_t)
            p1, p2 = double_metaphone(norm_t)
            if p1: expanded_tokens.append(p1.lower())
            if p2 and p2 != p1: expanded_tokens.append(p2.lower())
        
    scores = defaultdict(float)
    N = index.doc_count
    
    for field, weight in field_weights.items():
        avgdl = index.avg_lengths.get(field, 1)
        
        # Standard expanded tokens search
        for term in set(expanded_tokens):
            postings = search(index, term, field)
            if not postings:
                continue
            df_freq = len(postings)
            idf = math.log(1 + (N - df_freq + 0.5) / (df_freq + 0.5))
            
            for doc_id, tf in postings:
                dl = index.doc_lengths[field].get(doc_id, 1)
                num = tf * (k1 + 1)
                den = tf + k1 * (1 - b + b * (dl / avgdl))
                scores[doc_id] += weight * idf * (num / den)
                
        # Handle single-letter initial prefix match on name/relative_name fields
        if field in ['name', 'relative_name'] and initial_tokens:
            for init_ch in set(initial_tokens):
                matching_terms = [t for t in index.postings[field].keys() if t.startswith(init_ch)]
                for term in matching_terms:
                    postings = index.postings[field][term]
                    df_freq = len(postings)
                    idf = math.log(1 + (N - df_freq + 0.5) / (df_freq + 0.5))
                    for doc_id, tf in postings:
                        dl = index.doc_lengths[field].get(doc_id, 1)
                        num = tf * (k1 + 1)
                        den = tf + k1 * (1 - b + b * (dl / avgdl))
                        # Weight prefix matches appropriately
                        scores[doc_id] += 0.5 * weight * idf * (num / den)
                
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_scores[:top_k]

def substring_search_baseline(query_str, df, top_k=10):
    query_str = str(query_str).strip().lower()
    if not query_str:
        return []
    
    # Split query tokens to match substrings across name / relative / address
    q_tokens = query_str.split()
    
    names = df['name'].fillna('').astype(str).str.lower().values
    rnames = df['relative_name'].fillna('').astype(str).str.lower().values
    houses = df['house_no'].fillna('').astype(str).str.lower().values
    vids = df['voter_id'].values
    
    matches = []
    for i in range(len(names)):
        combined = f"{names[i]} {rnames[i]} {houses[i]}"
        # If full query in name or all tokens found in combined record
        if query_str in names[i] or all(tok in combined for tok in q_tokens):
            matches.append((vids[i], 1.0))
            if len(matches) >= top_k:
                break
    return matches

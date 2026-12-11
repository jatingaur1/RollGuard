import re
from collections import defaultdict
from .phonetics import double_metaphone

class InvertedIndex:
    def __init__(self):
        self.postings = defaultdict(lambda: defaultdict(list))
        self.doc_lengths = defaultdict(dict)
        self.avg_lengths = {}
        self.doc_count = 0
        self.doc_id_map = {}

def tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.split()

def build_index(df):
    index = InvertedIndex()
    index.doc_count = len(df)
    
    field_len_sums = defaultdict(int)
    
    for i, row in df.iterrows():
        doc_id = row['voter_id']
        index.doc_id_map[doc_id] = row.to_dict()
        
        fields = {
            'name': row.get('name', ''),
            'relative_name': row.get('relative_name', ''),
            'epic_no': row.get('epic_no', ''),
            'house_no': row.get('house_no', '')
        }
        
        for field, text in fields.items():
            tokens = tokenize(text)
            
            # Phonetic expansion for names
            if field in ['name', 'relative_name']:
                expanded = []
                for t in tokens:
                    expanded.append(t)
                    p1, p2 = double_metaphone(t)
                    if p1: expanded.append(p1.lower())
                    if p2 and p2 != p1: expanded.append(p2.lower())
                tokens = expanded
                
            term_freqs = defaultdict(int)
            for t in tokens:
                term_freqs[t] += 1
                
            index.doc_lengths[field][doc_id] = len(tokens)
            field_len_sums[field] += len(tokens)
            
            for term, freq in term_freqs.items():
                index.postings[field][term].append((doc_id, freq))
                
    for field, total_len in field_len_sums.items():
        index.avg_lengths[field] = total_len / max(1, index.doc_count)
        
    return index

def search(index, query, field=None):
    if field and field in index.postings:
        return index.postings[field].get(query, [])
    return []

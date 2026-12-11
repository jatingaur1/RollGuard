import pandas as pd

def get_overloaded_booths(df, threshold=1200):
    counts = df.groupby(['state_id', 'ac_id', 'booth_id']).size().reset_index(name='voter_count')
    return counts[counts['voter_count'] > threshold]

def get_split_families(df, exclude_ids=None):
    if exclude_ids:
        df = df[~df['voter_id'].isin(exclude_ids)]
    fam_booths = (
        df.drop_duplicates(subset=['family_id', 'state_id', 'ac_id', 'booth_id'])
        .groupby('family_id')
        .size()
        .reset_index(name='booth_count')
    )
    split_fams = fam_booths[fam_booths['booth_count'] > 1]['family_id']
    return df[df['family_id'].isin(split_fams)]

def get_booth_stats(df):
    return df.groupby(['state_id', 'ac_id', 'booth_id']).size().reset_index(name='voter_count')

def recommend_rebalancing(df, capacity=1200, exclude_ids=None, strategy="least_disruption"):
    """
    For each booth above capacity, greedily move whole households from that booth
    to the least-loaded booth in the SAME state and constituency that stays at or
    below capacity, until the booth is at or below capacity.
    strategy:
      - "least_disruption": smallest households first (default)
      - "fewest_moves": largest households first
    Never modifies df or stored data.
    Returns (moves_df, booth_counts_df).
    """
    if strategy not in ("least_disruption", "fewest_moves"):
        raise ValueError(f"Unknown strategy: {strategy!r}")
    ascending_members = (strategy == "least_disruption")

    clean_df = df.copy()
    if exclude_ids:
        clean_df = clean_df[~clean_df['voter_id'].isin(exclude_ids)]

    moves = []
    counts_records = []

    if clean_df.empty:
        moves_df = pd.DataFrame(columns=['family_id', 'members', 'from_booth', 'to_booth', 'state_id', 'ac_id'])
        counts_df = pd.DataFrame(columns=['state_id', 'ac_id', 'booth_id', 'before_count', 'after_count'])
        return moves_df, counts_df

    for (s_id, a_id), group in clean_df.groupby(['state_id', 'ac_id']):
        booth_counts = group.groupby('booth_id').size().to_dict()
        initial_counts = booth_counts.copy()

        # Overloaded booths in this state & AC
        overloaded_booths = [
            b for b, cnt in sorted(booth_counts.items(), key=lambda x: -x[1])
            if cnt > capacity
        ]

        for b_id in overloaded_booths:
            b_df = group[group['booth_id'] == b_id]
            fam_sizes = (
                b_df.groupby('family_id')
                .size()
                .reset_index(name='members')
                .sort_values(by=['members', 'family_id'], ascending=[ascending_members, True])
            )

            for _, fam_row in fam_sizes.iterrows():
                if booth_counts[b_id] <= capacity:
                    break
                fid = fam_row['family_id']
                m = fam_row['members']

                # Destination candidate booths in same state & AC that stay <= capacity
                eligible = [
                    dest for dest, cnt in booth_counts.items()
                    if dest != b_id and cnt + m <= capacity
                ]
                if not eligible:
                    continue

                best_dest = min(eligible, key=lambda dest: (booth_counts[dest], dest))

                booth_counts[b_id] -= m
                booth_counts[best_dest] += m
                moves.append({
                    'family_id': fid,
                    'members': m,
                    'from_booth': b_id,
                    'to_booth': best_dest,
                    'state_id': s_id,
                    'ac_id': a_id,
                })

        for b_id, before_cnt in initial_counts.items():
            counts_records.append({
                'state_id': s_id,
                'ac_id': a_id,
                'booth_id': b_id,
                'before_count': before_cnt,
                'after_count': booth_counts[b_id]
            })

    moves_df = pd.DataFrame(moves, columns=['family_id', 'members', 'from_booth', 'to_booth', 'state_id', 'ac_id'])
    counts_df = pd.DataFrame(counts_records, columns=['state_id', 'ac_id', 'booth_id', 'before_count', 'after_count'])
    return moves_df, counts_df

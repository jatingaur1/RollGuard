import os
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def write_to_lake(df, base_path='warehouse'):
    os.makedirs(base_path, exist_ok=True)
    for (state, ac, booth), group in df.groupby(['state_id', 'ac_id', 'booth_id']):
        dir_path = os.path.join(base_path, f"state_id={state}", f"ac_id={ac}", f"booth_id={booth}")
        os.makedirs(dir_path, exist_ok=True)
        
        # Parquet
        table = pa.Table.from_pandas(group)
        pq.write_table(table, os.path.join(dir_path, "data.parquet"))
        
        # JSON
        group.to_json(os.path.join(dir_path, "data.json"), orient="records")

def read_booth(state, ac, booth, base_path='warehouse'):
    dir_path = os.path.join(base_path, f"state_id={state}", f"ac_id={ac}", f"booth_id={booth}")
    file_path = os.path.join(dir_path, "data.parquet")
    if os.path.exists(file_path):
        return pd.read_parquet(file_path)
    return pd.DataFrame()

def read_ac(state, ac, base_path='warehouse'):
    dfs = []
    ac_path = os.path.join(base_path, f"state_id={state}", f"ac_id={ac}")
    if os.path.exists(ac_path):
        for booth_dir in os.listdir(ac_path):
            if booth_dir.startswith("booth_id="):
                file_path = os.path.join(ac_path, booth_dir, "data.parquet")
                if os.path.exists(file_path):
                    dfs.append(pd.read_parquet(file_path))
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

def read_all(base_path='warehouse'):
    dfs = []
    if os.path.exists(base_path):
        for state_dir in os.listdir(base_path):
            if state_dir.startswith("state_id="):
                s_path = os.path.join(base_path, state_dir)
                for ac_dir in os.listdir(s_path):
                    if ac_dir.startswith("ac_id="):
                        a_path = os.path.join(s_path, ac_dir)
                        for booth_dir in os.listdir(a_path):
                            if booth_dir.startswith("booth_id="):
                                file_path = os.path.join(a_path, booth_dir, "data.parquet")
                                if os.path.exists(file_path):
                                    dfs.append(pd.read_parquet(file_path))
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

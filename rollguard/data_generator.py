import pandas as pd
import numpy as np
import random

def generate_data(n_voters=12000, n_duplicates=350, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    
    first_names_male = [
        "Aarav", "Vihaan", "Aditya", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan",
        "Shaurya", "Atharva", "Suresh", "Ramesh", "Mohammad", "Mohd", "Rajesh", "Amit",
        "Rahul", "Rohan", "Manoj", "Dinesh", "Sanjay", "Vijay", "Anil", "Sunil", "Vikram",
        "Ajay", "Deepak", "Alok", "Pankaj", "Vikas", "Ashok", "Rakesh", "Gaurav", "Manish",
        "Sachin", "Kunal", "Harish", "Mukesh", "Pradeep", "Mahesh", "Naveen", "Satish",
        "Abhishek", "Rohit", "Vivek", "Praveen", "Santosh", "Vinod", "Hemant", "Yogesh"
    ]
    first_names_female = [
        "Priya", "Anjali", "Pooja", "Neha", "Kavita", "Sita", "Gita", "Sunita", "Anita",
        "Rekha", "Meena", "Shobha", "Usha", "Asha", "Sarita", "Geeta", "Mamta", "Laxmi",
        "Shanti", "Kamla", "Radha", "Rani", "Swati", "Divya", "Ritu", "Preeti", "Suman",
        "Sneha", "Kiran", "Madhu", "Archana", "Seema", "Manju", "Pushpa", "Chanda", "Bimla",
        "Vandana", "Shilpa", "Rashmi", "Jyoti", "Deepa", "Monika", "Payal", "Shikha", "Bhawna",
        "Namrata", "Kajal", "Sheetal", "Anuradha", "Nidhi"
    ]
    surnames = [
        "Kumar", "Sharma", "Singh", "Yadav", "Verma", "Patil", "Deshmukh", "Reddy", "Rao",
        "Gupta", "Das", "Choudhary", "Joshi", "Mishra", "Pandey", "Trivedi", "Shukla",
        "Agarwal", "Bansal", "Mehta", "Shah", "Parekh", "Kulkarni", "Jadhav", "Bhosale",
        "Pawar", "Shinde", "Nair", "Pillai", "Menon", "Iyer", "Iyengar", "Chatterjee",
        "Banerjee", "Mukherjee", "Bhattacharya", "Sengupta", "Dutta", "Ghosh", "Roy",
        "Malhotra", "Kapoor", "Khanna", "Bhatia", "Arora", "Saxena", "Srivastava", "Mathur",
        "Bhat", "Chauhan", "Rathore", "Shekhawat", "Tomar", "Solanki", "Parmar", "Gohil",
        "Naidu", "Chowdary", "Goud", "Reddappa"
    ]
    
    # 2 states x 3 ACs x 8-12 booths
    locations = []
    for s in [1, 2]:
        for ac in [1, 2, 3]:
            n_booths = random.randint(8, 12)
            for b in range(1, n_booths + 1):
                locations.append({"state_id": s, "ac_id": ac, "booth_id": b})
                
    # Overload 3-4 booths
    overloaded_indices = random.sample(range(len(locations)), min(4, len(locations)))
    
    records = []
    family_counter = 1
    
    # Generate base voters
    base_n = n_voters - n_duplicates
    
    voter_idx = 0
    while len(records) < base_n:
        # Give overloaded booths higher selection probability so they naturally reach > 1200
        if random.random() < 0.45 and overloaded_indices:
            loc_idx = random.choice(overloaded_indices)
        else:
            loc_idx = random.choice(range(len(locations)))
            
        loc = locations[loc_idx]
        
        # Family size
        f_size = random.randint(1, 5)
        fam_id = f"FAM_{family_counter:05d}"
        family_counter += 1
        
        house_no = f"{random.randint(1, 999)}/{random.choice(['A', 'B', 'C', ''])}"
        addr = f"Street {random.randint(1, 100)}, Area {random.randint(1, 50)}"
        fam_surname = random.choice(surnames)
        
        # Relative head for family
        rel_first = random.choice(first_names_male)
        rel_name = f"{rel_first} {fam_surname}"
        
        # Split families check
        split_family = random.random() < 0.05
        
        for _ in range(f_size):
            if len(records) >= base_n:
                break
                
            cur_loc = loc
            if split_family and random.random() < 0.5:
                cur_loc = random.choice(locations)
                
            gender = random.choice(["M", "F"])
            if gender == "M":
                fname = random.choice(first_names_male)
            else:
                fname = random.choice(first_names_female)
                
            name = f"{fname} {fam_surname}"
            
            # Ensure relative never has the same first name as the voter
            rel_type = random.choice(["F", "M", "H"])
            if rel_type == "H" and gender == "F":
                possible_r_names = [fn for fn in first_names_male if fn != fname]
                rname = f"{random.choice(possible_r_names)} {fam_surname}"
            elif rel_type == "M":
                possible_r_names = [fn for fn in first_names_female if fn != fname]
                rname = f"{random.choice(possible_r_names)} {fam_surname}"
            else:
                if rel_first == fname:
                    possible_r_names = [fn for fn in first_names_male if fn != fname]
                    rname = f"{random.choice(possible_r_names)} {fam_surname}"
                else:
                    rname = rel_name
                
            records.append({
                "voter_id": f"V{voter_idx:08d}",
                "epic_no": f"EPC{random.randint(1000000, 9999999)}",
                "name": name,
                "relative_name": rname,
                "relation_type": rel_type,
                "age": random.randint(18, 90),
                "gender": gender,
                "house_no": house_no,
                "address": addr,
                "family_id": fam_id,
                "state_id": cur_loc["state_id"],
                "ac_id": cur_loc["ac_id"],
                "booth_id": cur_loc["booth_id"]
            })
            voter_idx += 1
            
    df = pd.DataFrame(records)
    
    # Overload specific booths to > 1200 if not reached yet, using realistic voters
    for idx in overloaded_indices:
        loc = locations[idx]
        current_count = len(df[(df["state_id"] == loc["state_id"]) & 
                               (df["ac_id"] == loc["ac_id"]) & 
                               (df["booth_id"] == loc["booth_id"])])
        if current_count < 1205:
            needed = 1205 - current_count
            extras = []
            for _ in range(needed):
                gender = random.choice(["M", "F"])
                fname = random.choice(first_names_male if gender == "M" else first_names_female)
                sname = random.choice(surnames)
                r_fname_pool = [fn for fn in first_names_male if fn != fname]
                r_fname = random.choice(r_fname_pool)
                fam_id = f"FAM_{family_counter:05d}"
                family_counter += 1
                extras.append({
                    "voter_id": f"V{voter_idx:08d}",
                    "epic_no": f"EPC{random.randint(1000000, 9999999)}",
                    "name": f"{fname} {sname}",
                    "relative_name": f"{r_fname} {sname}",
                    "relation_type": "F",
                    "age": random.randint(18, 85),
                    "gender": gender,
                    "house_no": f"{random.randint(1, 999)}",
                    "address": f"Street {random.randint(1, 100)}, Area {random.randint(1, 50)}",
                    "family_id": fam_id,
                    "state_id": loc["state_id"],
                    "ac_id": loc["ac_id"],
                    "booth_id": loc["booth_id"]
                })
                voter_idx += 1
            df = pd.concat([df, pd.DataFrame(extras)], ignore_index=True)
    
    # Inject duplicates
    ground_truth = []
    new_records = []
    
    dup_types = (
        ["same_booth"] * 140 + 
        ["cross_booth"] * 140 + 
        ["shifted"] * 70
    )
    dup_types += ["same_booth"] * max(0, n_duplicates - len(dup_types))
    dup_types = dup_types[:n_duplicates]
    
    for i, dtype in enumerate(dup_types):
        orig_idx = random.randint(0, len(df)-1)
        orig = df.iloc[orig_idx].copy()
        dup_voter_id = f"D{voter_idx:08d}"
        voter_idx += 1
        
        orig_voter_id = orig["voter_id"]
        
        # Corrupt name
        if random.random() < 0.6:
            name_parts = orig["name"].split()
            first_n = name_parts[0]
            last_n = " ".join(name_parts[1:]) if len(name_parts) > 1 else ""
            
            if "Suresh" in first_n: first_n = first_n.replace("Suresh", "Sooresh")
            elif "Mohd" in first_n: first_n = first_n.replace("Mohd", "Mohammad")
            elif "Mohammad" in first_n: first_n = first_n.replace("Mohammad", "Mohd")
            elif "Rajesh" in first_n: first_n = "R."
            elif "Kumar" in last_n: last_n = last_n.replace("Kumar", "Kr.")
            elif "Sharma" in last_n: last_n = last_n.replace("Sharma", "Sharme")
            elif "a" in first_n: first_n = first_n.replace("a", "e", 1)
            elif "i" in first_n: first_n = first_n.replace("i", "ee", 1)
            elif len(first_n) > 2: first_n = first_n[0] + "."
            
            orig["name"] = f"{first_n} {last_n}".strip()
        
        # Corrupt relative name slightly
        if random.random() < 0.3:
            rel_parts = orig["relative_name"].split()
            if rel_parts:
                r_first = rel_parts[0]
                r_last = " ".join(rel_parts[1:]) if len(rel_parts) > 1 else ""
                if "Kumar" in r_last: r_last = r_last.replace("Kumar", "Kr.")
                elif "Sharma" in r_last: r_last = r_last.replace("Sharma", "Sharme")
                elif "a" in r_first: r_first = r_first.replace("a", "e", 1)
                orig["relative_name"] = f"{r_first} {r_last}".strip()
        
        # Corrupt age by at most 1-2 years
        if random.random() < 0.5:
            orig["age"] = int(orig["age"]) + random.choice([-2, -1, 1, 2])
            
        orig["voter_id"] = dup_voter_id
        orig["epic_no"] = f"EPC{random.randint(1000000, 9999999)}"
        
        if dtype == "same_booth":
            pass # keep location
        elif dtype == "cross_booth":
            same_ac_locs = [l for l in locations if l["state_id"] == orig["state_id"] and l["ac_id"] == orig["ac_id"]]
            new_loc = random.choice(same_ac_locs)
            orig["booth_id"] = new_loc["booth_id"]
        elif dtype == "shifted":
            same_state_locs = [l for l in locations if l["state_id"] == orig["state_id"] and l["ac_id"] != orig["ac_id"]]
            if same_state_locs:
                new_loc = random.choice(same_state_locs)
                orig["ac_id"] = new_loc["ac_id"]
                orig["booth_id"] = new_loc["booth_id"]
                
        new_records.append(orig.to_dict())
        ground_truth.append({
            "original_voter_id": orig_voter_id,
            "duplicate_voter_id": dup_voter_id,
            "dup_type": dtype
        })
        
    df = pd.concat([df, pd.DataFrame(new_records)], ignore_index=True)
    gt_df = pd.DataFrame(ground_truth)
    
    return df, gt_df

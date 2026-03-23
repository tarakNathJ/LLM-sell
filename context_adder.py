import json
import re

print("Loading dataset...")
data = []
with open("dataset/vahan_qa_dataset.jsonl", "r") as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

print("Loading aggregations to build context...")
# We need to load the CSV again to build a fast lookup table
import csv
from collections import defaultdict

state_year_fuel = defaultdict(int)
with open("output/alldata.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            year = int(row["year"])
            count = int(row["count"])
            state = row["state"].split("(")[0].strip()
            fuel = row["fuelType"].strip()
            if year >= 2020 and year <= 2026:
                state_year_fuel[(state, year, fuel)] += count
        except (ValueError, KeyError):
            pass

states_list = sorted(list(set(s for s, y, f in state_year_fuel.keys())))
fuels_list = sorted(list(set(f for s, y, f in state_year_fuel.keys())))
years_list = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

print("Adding input context...")

def extract_context(q, a):
    # Find mentioned states
    mentioned_states = [s for s in states_list if s in q or s in a]
    # Find mentioned years
    mentioned_years = [y for y in years_list if str(y) in q or str(y) in a]
    # Find mentioned fuels
    mentioned_fuels = [f for f in fuels_list if f in q or f in a]
    
    context_lines = []
    
    if not mentioned_states:
        context_lines.append("Data scope: National total or cross-state aggregation.")
    
    # If specific states and years are mentioned, provide some data points
    limit = 0
    for s in mentioned_states:
        for y in mentioned_years:
            if mentioned_fuels:
                for f in mentioned_fuels:
                    c = state_year_fuel.get((s, y, f), 0)
                    context_lines.append(f"DB Record | State: {s} | Year: {y} | Fuel: {f} | Count: {c:,}")
                    limit += 1
            else:
                # If no specific fuel, maybe it's a total question. Just give a summary mark
                context_lines.append(f"DB Record summary | State: {s} | Year: {y} | Data available across multiple fuel types.")
            
            if limit > 15: # Don't make context too huge
                break
        if limit > 15:
            break
                
    if not context_lines:
        context_lines.append("Reference: Vahan Vehicle Registration Database (2020-2026).")
        
    return "Context:\n" + "\n".join(context_lines)

# Apply context
for i, item in enumerate(data):
    ctx = extract_context(item['instruction'], item['output'])
    item['input'] = ctx
    if i < 3:
        print(f"\nExample {i+1}:")
        print(f"Q: {item['instruction']}")
        print(f"Input: {item['input']}")
        print(f"A: {item['output']}")

print("\nWriting updated dataset...")
with open("dataset/vahan_qa_dataset.jsonl", "w") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Done! All 16,905 pairs now have an 'input' context field.")

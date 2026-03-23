#!/usr/bin/env python3
"""
Best-of-the-Best JSONL Dataset Creator for Vahan Vehicle Registration Data
===========================================================================
Generates high-quality, diverse Q&A pairs from alldata.csv covering:
- All fuel types (Petrol, Diesel, CNG, Electric, Hybrid, LPG, etc.)
- All 34 Indian states
- Years 2020-2026 (7 continuous years)
- ~1400 RTOs

Output: dataset/vahan_qa_dataset.jsonl
Format: {"instruction": "question", "input": "", "output": "answer"}
"""

import csv
import json
import os
import random
import itertools
from collections import defaultdict

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_CSV = "output/alldata.csv"
OUTPUT_DIR = "dataset"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "vahan_qa_dataset.jsonl")
YEAR_RANGE = list(range(2026, 2019, -1))  # 2026, 2025, ..., 2020
random.seed(42)

# ============================================================
# DATA LOADING & CLEANING
# ============================================================
def load_and_clean_data(csv_path):
    """Load CSV and clean data. Handle quoted fields with commas."""
    data = []
    skipped = 0
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                year = int(row["year"])
                count = int(row["count"])
                state = row["state"].strip()
                rto = row["rtoName"].strip()
                fuel = row["fuelType"].strip()
                
                # Skip empty/invalid rows
                if not state or not fuel or not rto:
                    skipped += 1
                    continue
                
                # Only keep years 2020-2026
                if year not in YEAR_RANGE:
                    continue
                
                # Clean state name (remove number suffix like "Delhi(16)")
                state_clean = state.split("(")[0].strip()
                
                data.append({
                    "state": state_clean,
                    "state_raw": state,
                    "year": year,
                    "rto": rto,
                    "fuel": fuel,
                    "count": count
                })
            except (ValueError, KeyError) as e:
                skipped += 1
                continue
    
    print(f"Loaded {len(data)} records (skipped {skipped})")
    return data

# ============================================================
# PRE-COMPUTE AGGREGATIONS
# ============================================================
def build_aggregations(data):
    """Pre-compute all aggregations needed for Q&A generation."""
    agg = {}
    
    # 1. State + Year + Fuel -> count
    state_year_fuel = defaultdict(int)
    # 2. State + Year -> total across fuels
    state_year_total = defaultdict(int)
    # 3. State + Fuel -> total across years
    state_fuel_total = defaultdict(int)
    # 4. Year + Fuel -> total across states (national)
    year_fuel_total = defaultdict(int)
    # 5. Year -> national total
    year_total = defaultdict(int)
    # 6. State -> total across all years and fuels
    state_total = defaultdict(int)
    # 7. Fuel -> total across all states and years
    fuel_total = defaultdict(int)
    # 8. State + Year + RTO + Fuel -> count
    rto_fuel = defaultdict(int)
    # 9. State + Year + RTO -> total
    rto_year_total = defaultdict(int)
    # 10. State + RTO -> total across years
    rto_total = defaultdict(int)
    # 11. Grand total
    grand_total = 0
    
    all_states = set()
    all_fuels = set()
    all_years = set()
    state_rtos = defaultdict(set)
    
    for d in data:
        s, y, rto, f, c = d["state"], d["year"], d["rto"], d["fuel"], d["count"]
        
        state_year_fuel[(s, y, f)] += c
        state_year_total[(s, y)] += c
        state_fuel_total[(s, f)] += c
        year_fuel_total[(y, f)] += c
        year_total[y] += c
        state_total[s] += c
        fuel_total[f] += c
        rto_fuel[(s, y, rto, f)] += c
        rto_year_total[(s, y, rto)] += c
        rto_total[(s, rto)] += c
        grand_total += c
        
        all_states.add(s)
        all_fuels.add(f)
        all_years.add(y)
        state_rtos[s].add(rto)
    
    agg["state_year_fuel"] = dict(state_year_fuel)
    agg["state_year_total"] = dict(state_year_total)
    agg["state_fuel_total"] = dict(state_fuel_total)
    agg["year_fuel_total"] = dict(year_fuel_total)
    agg["year_total"] = dict(year_total)
    agg["state_total"] = dict(state_total)
    agg["fuel_total"] = dict(fuel_total)
    agg["rto_fuel"] = dict(rto_fuel)
    agg["rto_year_total"] = dict(rto_year_total)
    agg["rto_total"] = dict(rto_total)
    agg["grand_total"] = grand_total
    agg["all_states"] = sorted(all_states)
    agg["all_fuels"] = sorted(all_fuels)
    agg["all_years"] = sorted(all_years, reverse=True)
    agg["state_rtos"] = {s: sorted(list(rtos)) for s, rtos in state_rtos.items()}
    
    print(f"States: {len(all_states)}, Fuels: {len(all_fuels)}, Years: {len(all_years)}")
    print(f"Grand total registrations: {grand_total:,}")
    return agg

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def fmt(n):
    """Format number with commas."""
    return f"{n:,}"

def pct_change(old, new):
    """Calculate percentage change."""
    if old == 0:
        return "N/A (no registrations in base year)"
    change = ((new - old) / old) * 100
    return f"{change:+.1f}%"

def pct_share(part, total):
    """Calculate percentage share."""
    if total == 0:
        return "0.0%"
    return f"{(part / total * 100):.1f}%"

# Fuel type groupings for intelligent questions
FUEL_GROUPS = {
    "Electric Vehicles": ["PURE EV", "ELECTRIC(BOV)", "PLUG-IN HYBRID EV", "STRONG HYBRID EV"],
    "Petrol-based": ["PETROL", "PETROL/CNG", "PETROL/LPG", "PETROL/HYBRID", "PETROL/ETHANOL", "PETROL/METHANOL", "PETROL/HYBRID/CNG", "PETROL(E20)/CNG", "PETROL(E20)/HYBRID", "PETROL(E20)/HYBRID/CNG", "PETROL(E20)/LPG"],
    "Diesel-based": ["DIESEL", "DIESEL/HYBRID", "DUAL DIESEL/CNG", "DUAL DIESEL/BIO CNG", "DUAL DIESEL/LNG"],
    "CNG/Gas": ["CNG ONLY", "HCNG", "BIO-CNG/BIO-GAS", "LNG", "BIO-METHANE"],
    "Alternative Fuels": ["ETHANOL", "METHANOL", "BIO-DIESEL(B100)", "FLEX-FUEL(ETHANOL)", "FLEX-FUEL(BIO-DIESEL)", "DI-METHYL ETHER", "SOLAR", "FUEL CELL HYDROGEN", "HYDROGEN(ICE)"],
    "LPG": ["LPG ONLY"],
}

MAJOR_FUELS = ["PETROL", "DIESEL", "CNG ONLY", "PURE EV", "ELECTRIC(BOV)", "LPG ONLY", "PETROL/CNG", "DIESEL/HYBRID", "PETROL/HYBRID", "PETROL/LPG"]

# ============================================================
# Q&A GENERATORS — Each produces a list of (instruction, output)
# ============================================================

def gen_direct_lookup(agg):
    """Type 1: Direct lookup — How many [fuel] in [state] in [year]?"""
    qa_pairs = []
    templates = [
        ("How many {fuel} vehicles were registered in {state} in {year}?",
         "In {year}, {count} {fuel} vehicles were registered in {state}."),
        ("What is the {fuel} vehicle registration count for {state} in the year {year}?",
         "The {fuel} vehicle registration count for {state} in {year} was {count}."),
        ("Tell me the number of {fuel} vehicle registrations in {state} during {year}.",
         "During {year}, {state} recorded {count} {fuel} vehicle registrations."),
        ("How many vehicles with {fuel} fuel type were registered in {state} in {year}?",
         "{state} registered {count} vehicles with {fuel} fuel type in {year}."),
        ("{fuel} registrations in {state}, {year}?",
         "{state} had {count} {fuel} registrations in {year}."),
        ("Can you provide the {fuel} registration data for {state} in {year}?",
         "Yes, {state} registered {count} {fuel} vehicles in {year}."),
        ("What were the {fuel} vehicle registration numbers for {state} in {year}?",
         "The {fuel} vehicle registration number for {state} in {year} was {count}."),
        ("Give me {fuel} registration statistics for {state} in {year}.",
         "In {year}, {fuel} registrations in {state} totaled {count}."),
    ]
    
    for (s, y, f), count in agg["state_year_fuel"].items():
        if count > 0 and f in MAJOR_FUELS:
            for tmpl_q, tmpl_a in random.sample(templates, min(2, len(templates))):
                qa_pairs.append((
                    tmpl_q.format(fuel=f, state=s, year=y), ""
                    tmpl_a.format(fuel=f, state=s, year=y, count=fmt(count))
                ))
    
    # Also generate for less common fuels but fewer variations
    for (s, y, f), count in agg["state_year_fuel"].items():
        if count > 0 and f not in MAJOR_FUELS:
            tmpl_q, tmpl_a = random.choice(templates)
            qa_pairs.append((
                tmpl_q.format(fuel=f, state=s, year=y), ""
                tmpl_a.format(fuel=f, state=s, year=y, count=fmt(count))
            ))
    
    return qa_pairs

def gen_zero_count_lookup(agg):
    """Type 1b: Zero count lookups — important for the model to learn 'no registrations'."""
    qa_pairs = []
    templates = [
        ("How many {fuel} vehicles were registered in {state} in {year}?",
         "There were no {fuel} vehicles registered in {state} in {year}. The count was 0."),
        ("Were any {fuel} vehicles registered in {state} in {year}?",
         "No, there were no {fuel} vehicles registered in {state} in {year}."),
        ("What is the {fuel} registration count for {state} in {year}?",
         "The {fuel} registration count for {state} in {year} was 0. No vehicles of this fuel type were registered."),
    ]
    
    zero_entries = [(s, y, f) for (s, y, f), c in agg["state_year_fuel"].items() if c == 0]
    sampled = random.sample(zero_entries, min(800, len(zero_entries)))
    
    for s, y, f in sampled:
        tmpl_q, tmpl_a = random.choice(templates)
        qa_pairs.append((
            tmpl_q.format(fuel=f, state=s, year=y), ""
            tmpl_a.format(fuel=f, state=s, year=y)
        ))
    
    return qa_pairs

def gen_state_year_total(agg):
    """Type 2: Total registrations for a state in a year (all fuel types)."""
    qa_pairs = []
    templates = [
        ("What is the total number of vehicle registrations in {state} in {year}?",
         "The total number of vehicle registrations in {state} in {year} was {count}, across all fuel types."),
        ("How many total vehicles were registered in {state} during {year}?",
         "In {year}, a total of {count} vehicles were registered in {state} across all fuel types."),
        ("Total vehicle registrations for {state} in {year}?",
         "{state} had {count} total vehicle registrations in {year}."),
        ("Give me the overall vehicle registration figure for {state} in {year}.",
         "The overall vehicle registration figure for {state} in {year} was {count}."),
        ("What was the total count of all registered vehicles in {state} for the year {year}?",
         "For the year {year}, {state} had a total of {count} registered vehicles across all fuel categories."),
    ]
    
    for (s, y), count in agg["state_year_total"].items():
        for tmpl_q, tmpl_a in random.sample(templates, min(3, len(templates))):
            qa_pairs.append((
                tmpl_q.format(state=s, year=y), ""
                tmpl_a.format(state=s, year=y, count=fmt(count))
            ))
    
    return qa_pairs

def gen_fuel_comparison(agg):
    """Type 3: Compare two fuel types in a state for a year."""
    qa_pairs = []
    compare_templates = [
        ("Compare {fuel1} and {fuel2} vehicle registrations in {state} for {year}.",
         "In {state} for {year}: {fuel1} had {count1} registrations and {fuel2} had {count2} registrations. {comparison}."),
        ("Which had more registrations in {state} in {year}: {fuel1} or {fuel2}?",
         "In {state} in {year}, {fuel1} had {count1} and {fuel2} had {count2} registrations. {winner}."),
        ("How do {fuel1} and {fuel2} registrations compare in {state} during {year}?",
         "During {year} in {state}, {fuel1} had {count1} registrations while {fuel2} had {count2}. {comparison}."),
        ("{fuel1} vs {fuel2} registrations in {state}, {year}?",
         "In {state} ({year}): {fuel1} = {count1}, {fuel2} = {count2}. {comparison}."),
    ]
    
    fuel_pairs = list(itertools.combinations(MAJOR_FUELS[:6], 2))
    
    for state in agg["all_states"]:
        for year in agg["all_years"]:
            for f1, f2 in random.sample(fuel_pairs, min(3, len(fuel_pairs))):
                c1 = agg["state_year_fuel"].get((state, year, f1), 0)
                c2 = agg["state_year_fuel"].get((state, year, f2), 0)
                
                if c1 + c2 == 0:
                    continue
                
                if c1 > c2:
                    comparison = f"{f1} was higher by {fmt(c1 - c2)} registrations"
                    winner = f"{f1} had more registrations with {fmt(c1)} compared to {f2}'s {fmt(c2)}"
                elif c2 > c1:
                    comparison = f"{f2} was higher by {fmt(c2 - c1)} registrations"
                    winner = f"{f2} had more registrations with {fmt(c2)} compared to {f1}'s {fmt(c1)}"
                else:
                    comparison = f"Both had equal registrations at {fmt(c1)}"
                    winner = f"Both {f1} and {f2} had equal registrations at {fmt(c1)}"
                
                tmpl_q, tmpl_a = random.choice(compare_templates)
                qa_pairs.append((
                    tmpl_q.format(fuel1=f1, fuel2=f2, state=state, year=year), ""
                    tmpl_a.format(fuel1=f1, fuel2=f2, state=state, year=year,
                                 count1=fmt(c1), count2=fmt(c2),
                                 comparison=comparison, winner=winner)
                ))
    
    return qa_pairs

def gen_year_over_year_trend(agg):
    """Type 4: Year-over-year trend for a fuel type in a state."""
    qa_pairs = []
    templates = [
        ("How did {fuel} registrations change in {state} from {y1} to {y2}?",
         "{fuel} registrations in {state} changed from {c1} in {y1} to {c2} in {y2}, a change of {change}."),
        ("What is the trend of {fuel} vehicle registrations in {state} between {y1} and {y2}?",
         "The {fuel} registration trend in {state}: {c1} in {y1} → {c2} in {y2} ({change} change)."),
        ("Show me the growth of {fuel} registrations in {state} from {y1} to {y2}.",
         "{fuel} registrations in {state} went from {c1} ({y1}) to {c2} ({y2}), representing a {change} change."),
        ("Track {fuel} registration numbers in {state} from {y1} to {y2}.",
         "Tracking {fuel} in {state}: {y1}={c1} → {y2}={c2}. This is a {change} change over the period."),
    ]
    
    for state in agg["all_states"]:
        for fuel in MAJOR_FUELS:
            years = sorted(agg["all_years"])
            # Compare various year ranges
            year_ranges = [
                (years[0], years[-1]),  # First to last
                (years[-2], years[-1]),  # Second last to last
                (years[0], years[3]) if len(years) > 3 else None,
            ]
            
            for yr in year_ranges:
                if yr is None:
                    continue
                y1, y2 = yr
                c1 = agg["state_year_fuel"].get((state, y1, fuel), 0)
                c2 = agg["state_year_fuel"].get((state, y2, fuel), 0)
                
                if c1 + c2 == 0:
                    continue
                
                change = pct_change(c1, c2)
                tmpl_q, tmpl_a = random.choice(templates)
                qa_pairs.append((
                    tmpl_q.format(fuel=fuel, state=state, y1=y1, y2=y2), ""
                    tmpl_a.format(fuel=fuel, state=state, y1=y1, y2=y2,
                                 c1=fmt(c1), c2=fmt(c2), change=change)
                ))
    
    return qa_pairs

def gen_multi_year_trend(agg):
    """Type 4b: Full multi-year trend — show all years for a fuel in a state."""
    qa_pairs = []
    templates = [
        ("Show me the year-by-year {fuel} registration trend in {state} from 2020 to 2026.",
         "Year-by-year {fuel} registrations in {state}:\n{breakdown}\nTotal across all years: {total}."),
        ("What is the complete {fuel} registration history for {state} from 2020 to 2026?",
         "Complete {fuel} registration history for {state}:\n{breakdown}\nGrand total: {total}."),
        ("Give me {fuel} registration data for {state} across all available years.",
         "{fuel} registrations in {state} by year:\n{breakdown}\nOverall total: {total}."),
    ]
    
    for state in agg["all_states"]:
        for fuel in MAJOR_FUELS[:6]:
            years = sorted(agg["all_years"])
            breakdown_lines = []
            total = 0
            has_data = False
            for y in years:
                c = agg["state_year_fuel"].get((state, y, fuel), 0)
                breakdown_lines.append(f"- {y}: {fmt(c)}")
                total += c
                if c > 0:
                    has_data = True
            
            if not has_data:
                continue
            
            breakdown = "\n".join(breakdown_lines)
            tmpl_q, tmpl_a = random.choice(templates)
            qa_pairs.append((
                tmpl_q.format(fuel=fuel, state=state), ""
                tmpl_a.format(fuel=fuel, state=state, breakdown=breakdown, total=fmt(total))
            ))
    
    return qa_pairs

def gen_rankings(agg):
    """Type 5: Top/Bottom state rankings for a fuel type in a year."""
    qa_pairs = []
    
    top_templates = [
        ("Which state had the highest {fuel} registrations in {year}?",
         "In {year}, {top_state} had the highest {fuel} registrations with {top_count} vehicles. Top 5:\n{ranking}."),
        ("What are the top 5 states for {fuel} vehicle registrations in {year}?",
         "Top 5 states for {fuel} registrations in {year}:\n{ranking}."),
        ("Rank the states by {fuel} registrations in {year}.",
         "States ranked by {fuel} registrations in {year} (top 5):\n{ranking}."),
        ("Which states lead in {fuel} vehicle registrations for {year}?",
         "Leading states for {fuel} registrations in {year}:\n{ranking}."),
    ]
    
    bottom_templates = [
        ("Which state had the lowest {fuel} registrations in {year}?",
         "In {year}, the states with the lowest {fuel} registrations were:\n{ranking}."),
        ("What are the bottom 5 states for {fuel} vehicle registrations in {year}?",
         "Bottom 5 states for {fuel} registrations in {year}:\n{ranking}."),
    ]
    
    for year in agg["all_years"]:
        for fuel in MAJOR_FUELS[:6]:
            state_counts = []
            for state in agg["all_states"]:
                c = agg["state_year_fuel"].get((state, year, fuel), 0)
                state_counts.append((state, c))
            
            state_counts.sort(key=lambda x: x[1], reverse=True)
            
            # Top 5
            top5 = state_counts[:5]
            if top5[0][1] == 0:
                continue
            ranking_lines = [f"{i+1}. {s}: {fmt(c)}" for i, (s, c) in enumerate(top5)]
            ranking = "\n".join(ranking_lines)
            
            tmpl_q, tmpl_a = random.choice(top_templates)
            qa_pairs.append((
                tmpl_q.format(fuel=fuel, year=year), ""
                tmpl_a.format(fuel=fuel, year=year,
                             top_state=top5[0][0], top_count=fmt(top5[0][1]),
                             ranking=ranking)
            ))
            
            # Bottom 5 (non-zero)
            non_zero = [(s, c) for s, c in state_counts if c > 0]
            if len(non_zero) >= 5:
                bottom5 = non_zero[-5:]
                ranking_lines = [f"{i+1}. {s}: {fmt(c)}" for i, (s, c) in enumerate(bottom5)]
                ranking = "\n".join(ranking_lines)
                tmpl_q, tmpl_a = random.choice(bottom_templates)
                qa_pairs.append((
                    tmpl_q.format(fuel=fuel, year=year), ""
                    tmpl_a.format(fuel=fuel, year=year, ranking=ranking)
                ))
    
    return qa_pairs

def gen_national_totals(agg):
    """Type 6: National totals by year or fuel type."""
    qa_pairs = []
    
    # Year totals
    year_templates = [
        ("What is the total number of vehicles registered in India in {year}?",
         "In {year}, a total of {count} vehicles were registered across all states in India."),
        ("How many vehicles were registered across India in {year}?",
         "Across India, {count} vehicles were registered in {year}."),
        ("Total vehicle registrations in India for {year}?",
         "India's total vehicle registrations in {year}: {count}."),
        ("Give me India's total vehicle registration count for {year}.",
         "India registered a total of {count} vehicles in {year} across all fuel types and states."),
    ]
    
    for year, count in agg["year_total"].items():
        for tmpl_q, tmpl_a in random.sample(year_templates, min(2, len(year_templates))):
            qa_pairs.append((
                tmpl_q.format(year=year), ""
                tmpl_a.format(year=year, count=fmt(count))
            ))
    
    # National fuel totals
    fuel_templates = [
        ("How many {fuel} vehicles were registered in India from 2020 to 2026?",
         "From 2020 to 2026, a total of {count} {fuel} vehicles were registered across India."),
        ("What is the total {fuel} vehicle registration in India across all years?",
         "The total {fuel} vehicle registration in India from 2020 to 2026 was {count}."),
        ("Total {fuel} registrations nationally from 2020 to 2026?",
         "India's total {fuel} registrations (2020-2026): {count}."),
    ]
    
    for fuel, count in agg["fuel_total"].items():
        if count > 0:
            tmpl_q, tmpl_a = random.choice(fuel_templates)
            qa_pairs.append((
                tmpl_q.format(fuel=fuel), ""
                tmpl_a.format(fuel=fuel, count=fmt(count))
            ))
    
    # Grand total
    qa_pairs.append((
        "What is the total number of vehicles registered in India from 2020 to 2026?",
        f"From 2020 to 2026, India registered a grand total of {fmt(agg['grand_total'])} vehicles across all states, fuel types, and RTOs."
    ))
    qa_pairs.append((
        "How many total vehicle registrations are there in India between 2020 and 2026?",
        f"Between 2020 and 2026, India recorded a total of {fmt(agg['grand_total'])} vehicle registrations across all categories."
    ))
    
    return qa_pairs

def gen_rto_level(agg):
    """Type 7: RTO-level questions."""
    qa_pairs = []
    templates = [
        ("How many vehicles were registered at {rto} RTO in {state} in {year}?",
         "At {rto} RTO in {state}, {count} vehicles were registered in {year}."),
        ("What is the total registration count at {rto} in {state} for {year}?",
         "The total vehicle registration count at {rto} in {state} for {year} was {count}."),
        ("Vehicle registrations at {rto}, {state} in {year}?",
         "{rto} in {state} recorded {count} vehicle registrations in {year}."),
    ]
    
    # Sample RTO-level questions (can't do all — too many)
    rto_entries = [(s, y, rto, c) for (s, y, rto), c in agg["rto_year_total"].items() if c > 100]
    sampled = random.sample(rto_entries, min(3000, len(rto_entries)))
    
    for s, y, rto, count in sampled:
        tmpl_q, tmpl_a = random.choice(templates)
        qa_pairs.append((
            tmpl_q.format(rto=rto, state=s, year=y), ""
            tmpl_a.format(rto=rto, state=s, year=y, count=fmt(count))
        ))
    
    # RTO + specific fuel
    rto_fuel_templates = [
        ("How many {fuel} vehicles were registered at {rto} in {state} in {year}?",
         "At {rto} in {state}, {count} {fuel} vehicles were registered in {year}."),
        ("What is the {fuel} registration count at {rto} RTO in {state} for {year}?",
         "The {fuel} registration count at {rto} in {state} for {year} was {count}."),
    ]
    
    rto_fuel_entries = [(s, y, rto, f, c) for (s, y, rto, f), c in agg["rto_fuel"].items() 
                        if c > 50 and f in MAJOR_FUELS[:4]]
    sampled_rf = random.sample(rto_fuel_entries, min(2000, len(rto_fuel_entries)))
    
    for s, y, rto, f, count in sampled_rf:
        tmpl_q, tmpl_a = random.choice(rto_fuel_templates)
        qa_pairs.append((
            tmpl_q.format(fuel=f, rto=rto, state=s, year=y), ""
            tmpl_a.format(fuel=f, rto=rto, state=s, year=y, count=fmt(count))
        ))
    
    return qa_pairs

def gen_fuel_share(agg):
    """Type 8: Market share / percentage of a fuel type."""
    qa_pairs = []
    templates = [
        ("What percentage of vehicle registrations in {state} in {year} were {fuel}?",
         "In {state} in {year}, {fuel} vehicles accounted for {share} of all registrations ({fuel_count} out of {total})."),
        ("What is the market share of {fuel} vehicles in {state} for {year}?",
         "The market share of {fuel} vehicles in {state} for {year} was {share} ({fuel_count} out of {total} total registrations)."),
        ("How much of {state}'s {year} vehicle registrations were {fuel}?",
         "{fuel} made up {share} of {state}'s vehicle registrations in {year} ({fuel_count} out of {total})."),
    ]
    
    for state in agg["all_states"]:
        for year in agg["all_years"]:
            total = agg["state_year_total"].get((state, year), 0)
            if total == 0:
                continue
            for fuel in MAJOR_FUELS[:6]:
                fuel_count = agg["state_year_fuel"].get((state, year, fuel), 0)
                if fuel_count == 0:
                    continue
                share = pct_share(fuel_count, total)
                tmpl_q, tmpl_a = random.choice(templates)
                qa_pairs.append((
                    tmpl_q.format(fuel=fuel, state=state, year=year), ""
                    tmpl_a.format(fuel=fuel, state=state, year=year,
                                 share=share, fuel_count=fmt(fuel_count), total=fmt(total))
                ))
    
    return qa_pairs

def gen_fuel_group_questions(agg):
    """Type 9: Questions about fuel groups (all EVs, all petrol-based, etc.)."""
    qa_pairs = []
    
    for group_name, fuel_list in FUEL_GROUPS.items():
        for state in agg["all_states"]:
            for year in agg["all_years"]:
                total = 0
                breakdown_parts = []
                for fuel in fuel_list:
                    c = agg["state_year_fuel"].get((state, year, fuel), 0)
                    total += c
                    if c > 0:
                        breakdown_parts.append(f"{fuel}: {fmt(c)}")
                
                if total == 0:
                    continue
                
                breakdown = ", ".join(breakdown_parts)
                
                qa_pairs.append((
                f"How many {group_name} were registered in {state} in {year}?",
                "",
                f"In {state} in {year}, there were {fmt(total)} {group_name} registrations. Breakdown: {breakdown}."
            ))
                qa_pairs.append((
                f"What is the total {group_name} registration count for {state} in {year}?",
                "",
                f"The total {group_name} registrations in {state} for {year} was {fmt(total)}. This includes: {breakdown}."
            ))
    
    return qa_pairs

def gen_state_comparison(agg):
    """Type 10: Compare two states for a fuel type or total."""
    qa_pairs = []
    templates = [
        ("Compare vehicle registrations between {s1} and {s2} in {year}.",
         "In {year}: {s1} had {c1} total registrations and {s2} had {c2}. {comparison}."),
        ("Which state had more vehicle registrations in {year}: {s1} or {s2}?",
         "In {year}, {winner} had more registrations. {s1}: {c1}, {s2}: {c2}. {detail}."),
        ("How do {s1} and {s2} compare in total vehicle registrations for {year}?",
         "Comparing {year} totals: {s1} had {c1} and {s2} had {c2} registrations. {comparison}."),
    ]
    
    # Sample state pairs
    states = agg["all_states"]
    state_pairs = list(itertools.combinations(states, 2))
    sampled_pairs = random.sample(state_pairs, min(200, len(state_pairs)))
    
    for s1, s2 in sampled_pairs:
        year = random.choice(agg["all_years"])
        c1 = agg["state_year_total"].get((s1, year), 0)
        c2 = agg["state_year_total"].get((s2, year), 0)
        
        if c1 + c2 == 0:
            continue
        
        if c1 > c2:
            comparison = f"{s1} had {fmt(c1 - c2)} more registrations than {s2}"
            winner = s1
            detail = f"{s1} exceeded {s2} by {fmt(c1 - c2)} registrations"
        elif c2 > c1:
            comparison = f"{s2} had {fmt(c2 - c1)} more registrations than {s1}"
            winner = s2
            detail = f"{s2} exceeded {s1} by {fmt(c2 - c1)} registrations"
        else:
            comparison = "Both states had equal registrations"
            winner = "both states equally"
            detail = "Both had the same number"
        
        tmpl_q, tmpl_a = random.choice(templates)
        qa_pairs.append((
            tmpl_q.format(s1=s1, s2=s2, year=year), ""
            tmpl_a.format(s1=s1, s2=s2, year=year, c1=fmt(c1), c2=fmt(c2),
                         comparison=comparison, winner=winner, detail=detail)
        ))
    
    return qa_pairs

def gen_fuel_type_info(agg):
    """Type 11: General knowledge about fuel types available."""
    qa_pairs = []
    
    all_fuels_str = ", ".join(agg["all_fuels"])
    
    qa_pairs.extend([
        ("What fuel types are available in the Vahan vehicle registration data?",
         f"The Vahan vehicle registration data includes the following fuel types: {all_fuels_str}."),
        ("List all the fuel categories in the vehicle registration database.",
         f"The vehicle registration database contains these fuel categories: {all_fuels_str}."),
        ("How many different fuel types does the Vahan data cover?",
         f"The Vahan data covers {len(agg['all_fuels'])} different fuel types: {all_fuels_str}."),
        ("What types of vehicle fuels are tracked in the registration data?",
         f"The registration data tracks {len(agg['all_fuels'])} fuel types including: {all_fuels_str}."),
    ])
    
    # State-specific questions
    qa_pairs.extend([
        ("Which states are covered in the Vahan vehicle registration data?",
         f"The data covers {len(agg['all_states'])} Indian states and union territories: {', '.join(agg['all_states'])}."),
        ("How many states are in the vehicle registration database?",
         f"The database covers {len(agg['all_states'])} states and union territories across India."),
        ("What years of data are available in the Vahan registration dataset?",
         f"The dataset contains vehicle registration data for the years: {', '.join(str(y) for y in agg['all_years'])}."),
        ("What time period does the vehicle registration data cover?",
         f"The data covers {len(agg['all_years'])} years from {min(agg['all_years'])} to {max(agg['all_years'])}."),
    ])
    
    # Fuel group explanations
    for group_name, fuel_list in FUEL_GROUPS.items():
        present_fuels = [f for f in fuel_list if f in agg["all_fuels"]]
        if present_fuels:
            qa_pairs.append((
                f"What fuel types fall under the {group_name} category?",
                "",
                f"The {group_name} category includes: {', '.join(present_fuels)}."
            ))
    
    return qa_pairs

def gen_national_year_fuel_breakdown(agg):
    """Type 12: National breakdown by fuel type for a year."""
    qa_pairs = []
    
    for year in agg["all_years"]:
        fuel_counts = []
        for fuel in agg["all_fuels"]:
            c = agg["year_fuel_total"].get((year, fuel), 0)
            if c > 0:
                fuel_counts.append((fuel, c))
        
        fuel_counts.sort(key=lambda x: x[1], reverse=True)
        top10 = fuel_counts[:10]
        breakdown = "\n".join([f"- {f}: {fmt(c)}" for f, c in top10])
        total = agg["year_total"].get(year, 0)
        
        qa_pairs.append((
                f"What is the breakdown of vehicle registrations by fuel type in India for {year}?",
                "",
                f"Vehicle registration breakdown by fuel type in India for {year} (top 10):\n{breakdown}\nTotal: {fmt(total)}."
            ))
        qa_pairs.append((
                f"Show me the fuel-wise vehicle registration distribution in India for {year}.",
                "",
                f"Fuel-wise distribution of vehicle registrations in India ({year}):\n{breakdown}\nTotal registrations: {fmt(total)}."
            ))
    
    return qa_pairs

def gen_state_fuel_breakdown(agg):
    """Type 13: State-level breakdown by fuel type for a year."""
    qa_pairs = []
    
    for state in agg["all_states"]:
        for year in random.sample(agg["all_years"], min(3, len(agg["all_years"]))):
            fuel_counts = []
            for fuel in agg["all_fuels"]:
                c = agg["state_year_fuel"].get((state, year, fuel), 0)
                if c > 0:
                    fuel_counts.append((fuel, c))
            
            if not fuel_counts:
                continue
            
            fuel_counts.sort(key=lambda x: x[1], reverse=True)
            top = fuel_counts[:8]
            breakdown = "\n".join([f"- {f}: {fmt(c)}" for f, c in top])
            total = agg["state_year_total"].get((state, year), 0)
            
            qa_pairs.append((
                f"Show me the fuel-wise breakdown of vehicle registrations in {state} for {year}.",
                "",
                f"Fuel-wise breakdown of vehicle registrations in {state} for {year}:\n{breakdown}\nTotal: {fmt(total)}."
            ))
    
    return qa_pairs

def gen_ev_specific(agg):
    """Type 14: EV-specific questions (since this is a hot topic)."""
    qa_pairs = []
    ev_fuels = ["PURE EV", "ELECTRIC(BOV)", "PLUG-IN HYBRID EV", "STRONG HYBRID EV"]
    
    for state in agg["all_states"]:
        for year in agg["all_years"]:
            ev_total = sum(agg["state_year_fuel"].get((state, year, f), 0) for f in ev_fuels)
            total = agg["state_year_total"].get((state, year), 0)
            
            if ev_total == 0:
                continue
            
            share = pct_share(ev_total, total)
            
            qa_pairs.append((
                f"How many electric vehicles were registered in {state} in {year}?",
                "",
                f"In {year}, {state} registered {fmt(ev_total)} electric vehicles (including Pure EV, Electric BOV, Plug-in Hybrid EV, and Strong Hybrid EV), which is {share} of total registrations ({fmt(total)})."
            ))
            
            qa_pairs.append((
                f"What is the EV adoption rate in {state} for {year}?",
                "",
                f"The EV adoption rate in {state} for {year} was {share}, with {fmt(ev_total)} electric vehicles out of {fmt(total)} total registrations."
            ))
    
    # EV growth trend nationally
    ev_by_year = {}
    for year in sorted(agg["all_years"]):
        ev_total = sum(agg["year_fuel_total"].get((year, f), 0) for f in ev_fuels)
        ev_by_year[year] = ev_total
    
    trend_lines = [f"- {y}: {fmt(c)}" for y, c in sorted(ev_by_year.items())]
    trend = "\n".join(trend_lines)
    
    qa_pairs.append((
        "What is the national EV registration trend in India from 2020 to 2026?",
        f"National EV registration trend in India:\n{trend}"
    ))
    qa_pairs.append((
        "How has electric vehicle adoption grown in India from 2020 to 2026?",
        f"Electric vehicle registrations in India by year:\n{trend}"
    ))
    
    return qa_pairs

def gen_rto_ranking(agg):
    """Type 15: Top RTOs in a state."""
    qa_pairs = []
    
    for state in agg["all_states"]:
        for year in random.sample(agg["all_years"], min(2, len(agg["all_years"]))):
            rto_counts = []
            for rto in agg["state_rtos"].get(state, []):
                c = agg["rto_year_total"].get((state, year, rto), 0)
                rto_counts.append((rto, c))
            
            rto_counts.sort(key=lambda x: x[1], reverse=True)
            top5 = rto_counts[:5]
            
            if not top5 or top5[0][1] == 0:
                continue
            
            ranking = "\n".join([f"{i+1}. {rto}: {fmt(c)}" for i, (rto, c) in enumerate(top5)])
            
            qa_pairs.append((
                f"Which are the top 5 RTOs by vehicle registrations in {state} in {year}?",
                "",
                f"Top 5 RTOs by vehicle registrations in {state} ({year}):\n{ranking}."
            ))
    
    return qa_pairs

def gen_yoy_national_growth(agg):
    """Type 16: Year-over-year national growth."""
    qa_pairs = []
    years = sorted(agg["all_years"])
    
    for i in range(len(years) - 1):
        y1, y2 = years[i], years[i+1]
        c1 = agg["year_total"].get(y1, 0)
        c2 = agg["year_total"].get(y2, 0)
        change = pct_change(c1, c2)
        
        qa_pairs.append((
                f"How did national vehicle registrations change from {y1} to {y2}?",
                "",
                f"National vehicle registrations changed from {fmt(c1)} in {y1} to {fmt(c2)} in {y2}, a {change} change."
            ))
        qa_pairs.append((
                f"Compare India's vehicle registration numbers between {y1} and {y2}.",
                "",
                f"India's vehicle registrations: {y1} = {fmt(c1)}, {y2} = {fmt(c2)}. Change: {change}."
            ))
    
    return qa_pairs

def gen_state_year_ranking(agg):
    """Type 17: Rank states by total registrations for a year."""
    qa_pairs = []
    
    for year in agg["all_years"]:
        state_counts = [(s, agg["state_year_total"].get((s, year), 0)) for s in agg["all_states"]]
        state_counts.sort(key=lambda x: x[1], reverse=True)
        
        top10 = state_counts[:10]
        ranking = "\n".join([f"{i+1}. {s}: {fmt(c)}" for i, (s, c) in enumerate(top10)])
        
        qa_pairs.append((
                f"Which are the top 10 states by total vehicle registrations in {year}?",
                "",
                f"Top 10 states by total vehicle registrations in {year}:\n{ranking}."
            ))
        qa_pairs.append((
                f"Rank the top states by number of vehicles registered in {year}.",
                "",
                f"States ranked by total vehicles registered in {year} (top 10):\n{ranking}."
            ))
    
    return qa_pairs

def gen_conversational_qa(agg):
    """Type 18: Natural conversational questions that feel human-like."""
    qa_pairs = []
    
    # Pick some interesting data points
    for state in random.sample(agg["all_states"], min(15, len(agg["all_states"]))):
        for year in agg["all_years"]:
            total = agg["state_year_total"].get((state, year), 0)
            petrol = agg["state_year_fuel"].get((state, year, "PETROL"), 0)
            diesel = agg["state_year_fuel"].get((state, year, "DIESEL"), 0)
            ev = agg["state_year_fuel"].get((state, year, "PURE EV"), 0) + agg["state_year_fuel"].get((state, year, "ELECTRIC(BOV)"), 0)
            
            if total == 0:
                continue
            
            qa_pairs.append((
                f"Tell me about vehicle registrations in {state} in {year}.",
                "",
                f"In {year}, {state} had {fmt(total)} total vehicle registrations. The major fuel types were: Petrol ({fmt(petrol)}), Diesel ({fmt(diesel)}), and Electric Vehicles ({fmt(ev)}). Petrol vehicles made up {pct_share(petrol, total)} of all registrations."
            ))
            
            qa_pairs.append((
                f"I want to know the vehicle registration details for {state} in {year}. Can you help?",
                "",
                f"Sure! In {year}, {state} registered {fmt(total)} vehicles in total. Here's the breakdown: Petrol had {fmt(petrol)} registrations ({pct_share(petrol, total)}), Diesel had {fmt(diesel)} ({pct_share(diesel, total)}), and Electric Vehicles had {fmt(ev)} ({pct_share(ev, total)})."
            ))
    
    return qa_pairs

def gen_what_if_questions(agg):
    """Type 19: Analytical/reasoning questions."""
    qa_pairs = []
    
    for state in agg["all_states"]:
        years = sorted(agg["all_years"])
        y_latest = years[-1]
        y_prev = years[-2]
        
        total_latest = agg["state_year_total"].get((state, y_latest), 0)
        total_prev = agg["state_year_total"].get((state, y_prev), 0)
        
        if total_latest == 0 or total_prev == 0:
            continue
        
        change = pct_change(total_prev, total_latest)
        
        qa_pairs.append((
                f"Is the vehicle market growing or declining in {state}?",
                "",
                f"Based on the registration data, {state}'s vehicle market went from {fmt(total_prev)} registrations in {y_prev} to {fmt(total_latest)} in {y_latest}, a {change} change. {'The market is growing.' if total_latest > total_prev else 'The market is declining.' if total_latest < total_prev else 'The market is stable.'}"
            ))
        
        # EV penetration analysis
        ev_latest = sum(agg["state_year_fuel"].get((state, y_latest, f), 0) 
                       for f in ["PURE EV", "ELECTRIC(BOV)", "PLUG-IN HYBRID EV", "STRONG HYBRID EV"])
        ev_prev = sum(agg["state_year_fuel"].get((state, y_prev, f), 0)
                     for f in ["PURE EV", "ELECTRIC(BOV)", "PLUG-IN HYBRID EV", "STRONG HYBRID EV"])
        
        if ev_latest > 0:
            ev_change = pct_change(ev_prev, ev_latest)
            qa_pairs.append((
                f"How is EV adoption progressing in {state}?",
                "",
                f"EV adoption in {state}: {fmt(ev_prev)} EVs in {y_prev} → {fmt(ev_latest)} in {y_latest} ({ev_change}). EVs now represent {pct_share(ev_latest, total_latest)} of total vehicle registrations in the state."
            ))
    
    return qa_pairs

# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("VAHAN BEST-QUALITY DATASET CREATOR")
    print("=" * 60)
    
    # Load data
    print("\n[1/4] Loading and cleaning data...")
    data = load_and_clean_data(INPUT_CSV)
    
    # Build aggregations
    print("\n[2/4] Building aggregations...")
    agg = build_aggregations(data)
    
    # Generate Q&A pairs
    print("\n[3/4] Generating Q&A pairs...")
    
    generators = [
        ("Direct Lookup", gen_direct_lookup),
        ("Zero Count Lookup", gen_zero_count_lookup),
        ("State Year Total", gen_state_year_total),
        ("Fuel Comparison", gen_fuel_comparison),
        ("Year-over-Year Trend", gen_year_over_year_trend),
        ("Multi-Year Trend", gen_multi_year_trend),
        ("Rankings (State)", gen_rankings),
        ("National Totals", gen_national_totals),
        ("RTO Level", gen_rto_level),
        ("Market Share", gen_fuel_share),
        ("Fuel Group Questions", gen_fuel_group_questions),
        ("State Comparison", gen_state_comparison),
        ("Fuel Type Info", gen_fuel_type_info),
        ("National Breakdown", gen_national_year_fuel_breakdown),
        ("State Fuel Breakdown", gen_state_fuel_breakdown),
        ("EV Specific", gen_ev_specific),
        ("RTO Ranking", gen_rto_ranking),
        ("National Growth", gen_yoy_national_growth),
        ("State Year Ranking", gen_state_year_ranking),
        ("Conversational Q&A", gen_conversational_qa),
        ("Analytical Questions", gen_what_if_questions),
    ]
    
    all_qa = []
    for name, gen_fn in generators:
        pairs = gen_fn(agg)
        print(f"  {name}: {len(pairs)} pairs")
        all_qa.extend(pairs)
    
    print(f"\n  TOTAL before dedup: {len(all_qa)}")
    
    # Deduplicate by question
    seen = set()
    unique_qa = []
    for q, ctx, a in all_qa:
        q_normalized = q.strip().lower()
        if q_normalized not in seen:
            seen.add(q_normalized)
            unique_qa.append((q, ctx, a))
    
    print(f"  TOTAL after dedup: {len(unique_qa)}")
    
    # Shuffle
    random.shuffle(unique_qa)
    
    # Write JSONL
    print("\n[4/4] Writing JSONL dataset...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for q, ctx, a in unique_qa:
            # We will use the input field for RAG context
            entry = {
                "instruction": q,
                "input": ctx,
                "output": a
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"\n{'=' * 60}")
    print(f"DATASET CREATED SUCCESSFULLY!")
    print(f"{'=' * 60}")
    print(f"File: {OUTPUT_FILE}")
    print(f"Total Q&A pairs: {len(unique_qa)}")
    print(f"File size: {file_size_mb:.1f} MB")
    print(f"Years covered: {min(agg['all_years'])} - {max(agg['all_years'])}")
    print(f"States covered: {len(agg['all_states'])}")
    print(f"Fuel types: {len(agg['all_fuels'])}")
    print(f"Question categories: {len(generators)}")
    
    # Print sample entries
    print(f"\n{'=' * 60}")
    print("SAMPLE ENTRIES:")
    print(f"{'=' * 60}")
    for i, (q, ctx, a) in enumerate(unique_qa[:5]):
        print(f"\n--- Sample {i+1} ---")
        print(f"Q: {q}")
        print(f"A: {a}")

if __name__ == "__main__":
    main()

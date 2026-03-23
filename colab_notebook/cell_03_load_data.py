import json
import random

# Load JSONL dataset
data = []
with open("vahan_qa_dataset.jsonl", "r") as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

print(f"📊 Total Q&A pairs: {len(data)}")

# Show 3 sample entries
for i in range(3):
    print(f"\n--- Sample {i+1} ---")
    print(f"Q: {data[i]['instruction']}")
    print(f"A: {data[i]['output'][:200]}")

# 90/10 train/validation split
random.seed(42)
random.shuffle(data)
split_idx = int(len(data) * 0.9)
train_data = data[:split_idx]
val_data = data[split_idx:]

# Save splits
for name, d in [("train", train_data), ("val", val_data)]:
    with open(f"{name}.jsonl", "w") as f:
        for item in d:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"\n✅ Train: {len(train_data)} | Validation: {len(val_data)}")

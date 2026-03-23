from datasets import Dataset
import json

SYSTEM_PROMPT = (
    "You are an expert assistant for Indian vehicle registration data from the Vahan database. "
    "You provide accurate answers about vehicle registrations across all Indian states, RTOs, "
    "fuel types (Petrol, Diesel, CNG, Electric, Hybrid, LPG, etc.), and years (2020-2026). "
    "Always provide specific numbers and details."
)

USER_TAG = chr(60) + '|user|' + chr(62)
SYSTEM_TAG = chr(60) + '|system|' + chr(62)
ASSISTANT_TAG = chr(60) + '|assistant|' + chr(62)
EOS = chr(60) + '/s' + chr(62)

def format_chat(sample):
    instruction = sample['instruction']
    output = sample['output']
    text = (
        SYSTEM_TAG + chr(10)
        + SYSTEM_PROMPT + EOS + chr(10)
        + USER_TAG + chr(10)
        + instruction + EOS + chr(10)
        + ASSISTANT_TAG + chr(10)
        + output + EOS
    )
    return {'text': text}

# Load train and val
train_items = []
with open('train.jsonl', 'r') as f:
    for line in f:
        if line.strip():
            train_items.append(json.loads(line))

val_items = []
with open('val.jsonl', 'r') as f:
    for line in f:
        if line.strip():
            val_items.append(json.loads(line))

train_dataset = Dataset.from_list(train_items).map(format_chat)
val_dataset = Dataset.from_list(val_items).map(format_chat)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"
Sample formatted text:
{train_dataset[0]['text'][:500]}")

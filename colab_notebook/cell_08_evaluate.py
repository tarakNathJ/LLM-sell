import json
import torch
from rouge_score import rouge_scorer

# Switch to inference mode
FastLanguageModel.for_inference(model)

scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

# Load validation data
val_items = []
with open('val.jsonl', 'r') as f:
    for line in f:
        if line.strip():
            val_items.append(json.loads(line))

# Evaluate on a sample (adjust size as needed)
eval_size = min(200, len(val_items))
eval_sample = val_items[:eval_size]

correct = 0
total_rouge = 0
results = []

print(f"Evaluating on {eval_size} samples...")
print("=" * 50)

for i, item in enumerate(eval_sample):
    question = item['instruction']
    expected = item['output']
    
    # Format prompt
    prompt = (
        SYSTEM_TAG + chr(10)
        + SYSTEM_PROMPT + EOS + chr(10)
        + USER_TAG + chr(10)
        + question + EOS + chr(10)
        + ASSISTANT_TAG + chr(10)
    )
    
    inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
    
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False,
        )
    
    generated = tokenizer.decode(output_ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    
    # ROUGE-L score
    rouge_result = scorer.score(expected, generated)
    rouge_l = rouge_result['rougeL'].fmeasure
    total_rouge += rouge_l
    
    # Check if key numbers match (extract numbers from both)
    import re
    expected_nums = set(re.findall(r'[0-9,]+', expected.replace(',', '')))
    generated_nums = set(re.findall(r'[0-9,]+', generated.replace(',', '')))
    
    # Consider correct if main numbers match
    is_correct = len(expected_nums) > 0 and expected_nums.issubset(generated_nums)
    if is_correct:
        correct += 1
    
    if i < 5 or (i % 50 == 0):
        print(f"
[{i+1}/{eval_size}] Q: {question[:80]}...")
        print(f"  Expected: {expected[:100]}...")
        print(f"  Got:      {generated[:100]}...")
        print(f"  ROUGE-L: {rouge_l:.3f} | Match: {is_correct}")

accuracy = correct / eval_size * 100
avg_rouge = total_rouge / eval_size

print(f"
" + "=" * 50)
print(f"EVALUATION RESULTS")
print(f"=" * 50)
print(f"Samples evaluated: {eval_size}")
print(f"Number accuracy (exact match): {accuracy:.1f}%")
print(f"Average ROUGE-L: {avg_rouge:.3f}")
print(f"Correct predictions: {correct}/{eval_size}")

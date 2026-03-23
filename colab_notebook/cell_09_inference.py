# Interactive inference demo
FastLanguageModel.for_inference(model)

def ask_vahan(question):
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
    
    answer = tokenizer.decode(output_ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    return answer

# Test with various question types
test_questions = [
    "How many PETROL vehicles were registered in Maharashtra in 2025?",
    "Compare Diesel and Petrol registrations in Tamil Nadu for 2024.",
    "What is the total number of vehicles registered in India in 2025?",
    "Which state had the highest PURE EV registrations in 2024?",
    "How did Electric Vehicle registrations change in Karnataka from 2020 to 2025?",
    "What fuel types are available in the vehicle registration data?",
    "What is the EV adoption rate in Delhi for 2025?",
    "Show me the year-by-year DIESEL registration trend in Gujarat from 2020 to 2026.",
]

print("=" * 60)
print("INTERACTIVE DEMO - VAHAN VEHICLE DATA Q&A")
print("=" * 60)

for q in test_questions:
    answer = ask_vahan(q)
    print(f"
Q: {q}")
    print(f"A: {answer}")
    print("-" * 40)

# Custom question
print("
" + "=" * 60)
print("=" * 60)
# Uncomment to use:
# custom_q = input("Enter your question: ")
# print(f"A: {ask_vahan(custom_q)}")

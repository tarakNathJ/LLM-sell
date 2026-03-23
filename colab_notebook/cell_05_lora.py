# Add LoRA adapters to the model
model = FastLanguageModel.get_peft_model(
    model,
    r=64,                               # LoRA rank (higher = more capacity)
    target_modules=[                     # Which layers to fine-tune
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=128,                     # Scaling factor (2x rank)
    lora_dropout=0,                     # Unsloth optimized — 0 is fastest
    bias="none",
    use_gradient_checkpointing="unsloth",  # Saves ~30% VRAM
    random_state=42,
    use_rslora=True,                    # Rank-stabilized LoRA
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_p = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA configured!")
print(f"   Trainable: {trainable:,} / {total_p:,} ({100*trainable/total_p:.2f}%)")

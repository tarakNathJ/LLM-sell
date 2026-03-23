from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    dataset_text_field='text',
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=True,       # Packs short sequences together for efficiency
    args=TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,    # Effective batch = 16
        warmup_ratio=0.05,
        num_train_epochs=3,               # 3 epochs for good convergence
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=25,
        optim='adamw_8bit',
        weight_decay=0.01,
        lr_scheduler_type='cosine',
        seed=42,
        output_dir='outputs',
        save_strategy='epoch',
        report_to='none',
    ),
)

print("Starting training...")
print(f"Epochs: 3 | Batch: 4 | Grad Accum: 4 | Effective Batch: 16")
print(f"Learning Rate: 2e-4 | Optimizer: AdamW 8-bit")
print("="*50)

import torch
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
print(f"GPU: {gpu_stats.name} | VRAM reserved: {start_gpu} GB")
print("="*50)

trainer_stats = trainer.train()

print(f"Total training time: {trainer_stats.metrics['train_runtime']:.0f} seconds")
print(f"Final loss: {trainer_stats.metrics['train_loss']:.4f}")
used_mem = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
print(f"Peak GPU memory: {used_mem} GB")

from unsloth import FastLanguageModel
import torch

MAX_SEQ_LENGTH = 2048

# Load TinyLlama-1.1B with 4-bit quantization
# This fits perfectly in the free T4 GPU (16GB VRAM)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/tinyllama-chat",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,          # Auto-detect (float16 for T4)
    load_in_4bit=True,   # QLoRA quantization
)

gpu_used = torch.cuda.memory_allocated() / 1024**3
gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"✅ Model: TinyLlama-1.1B (4-bit quantized)")
print(f"   GPU: {gpu_used:.1f} / {gpu_total:.1f} GB used")

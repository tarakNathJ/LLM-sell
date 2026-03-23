# 🚀 Vahan Vehicle Data — LLM Fine-Tuning on Google Colab

## How to Use

1. Open [Google Colab](https://colab.research.google.com)
2. **Runtime > Change runtime type > T4 GPU**
3. Create cells and paste code from each file below **in order**
4. Upload `dataset/vahan_qa_dataset.jsonl` when prompted

## Cells (paste in order):

| Cell | File | Description |
|------|------|-------------|
| 1 | `cell_01_install.py` | Install all dependencies |
| 2 | `cell_02_upload.py` | Upload your dataset file |
| 3 | `cell_03_load_data.py` | Load & split into train/val |
| 4 | `cell_04_load_model.py` | Load TinyLlama-1.1B (4-bit) |
| 5 | `cell_05_lora.py` | Configure LoRA adapters |
| 6 | `cell_06_format.py` | Format data for training |
| 7 | `cell_07_train.py` | Train the model |
| 8 | `cell_08_evaluate.py` | Evaluate accuracy + ROUGE |
| 9 | `cell_09_inference.py` | Interactive Q&A demo |
| 10 | `cell_10_save.py` | Save model to Drive |

## Target: 98%+ Accuracy
Achievable because the data is structured/factual — the model learns key-value lookups from clean Q&A pairs.

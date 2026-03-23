# Save the fine-tuned model

# Option 1: Save to Google Drive
from google.colab import drive
drive.mount('/content/drive')

save_path = '/content/drive/MyDrive/vahan_llm_model'
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"Model saved to Google Drive: {save_path}")

# Option 2: Save locally and download
# model.save_pretrained('vahan_model_local')
# tokenizer.save_pretrained('vahan_model_local')
# from google.colab import files
# files.download('vahan_model.zip')

# Option 3: Push to HuggingFace Hub (optional)
# model.push_to_hub('YOUR_USERNAME/vahan-vehicle-llm', token='YOUR_HF_TOKEN')
# tokenizer.push_to_hub('YOUR_USERNAME/vahan-vehicle-llm', token='YOUR_HF_TOKEN')

print("Done! Your fine-tuned Vahan LLM is saved.")

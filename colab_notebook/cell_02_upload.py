from google.colab import files
import os

# Upload your dataset file
print("📁 Select your vahan_qa_dataset.jsonl file...")
uploaded = files.upload()

for fname in uploaded.keys():
    size_mb = os.path.getsize(fname) / (1024 * 1024)
    print(f"✅ Uploaded: {fname} ({size_mb:.1f} MB)")

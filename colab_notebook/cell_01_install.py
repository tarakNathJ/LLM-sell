
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
!pip install datasets evaluate rouge_score scikit-learn

# After running this cell for the FIRST TIME:
# Go to Runtime > Restart runtime
# Then SKIP this cell and run from Cell 2
print("✅ All packages installed!")
print("⚠️ FIRST TIME ONLY: Restart runtime now, then skip this cell")

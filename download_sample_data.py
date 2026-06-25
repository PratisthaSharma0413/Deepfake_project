
import os
import urllib.request
import zipfile

print("📥 Downloading sample dataset...")

os.makedirs("data/train/real", exist_ok=True)
os.makedirs("data/train/fake", exist_ok=True)
os.makedirs("data/test/real", exist_ok=True)
os.makedirs("data/test/fake", exist_ok=True)

print("✅ Folders created!")
print("\n⚠️ Since datasets are large, you need to:")
print("1. Go to: https://www.kaggle.com/datasets/sanikamal/140k-real-and-fake-faces")
print("2. Download and extract the files")
print("3. Put REAL images in: data/train/real/ and data/test/real/")
print("4. Put FAKE images in: data/train/fake/ and data/test/fake/")
print("\nOR for quick testing, you can download a smaller dataset.")
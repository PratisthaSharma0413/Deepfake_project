import os

print("DATA CHECK")
print("=" * 40)

train_real = len(os.listdir("data/train/real_faces"))
train_fake = len(os.listdir("data/train/fake_faces"))
test_real = len(os.listdir("data/test/real_faces"))
test_fake = len(os.listdir("data/test/fake_faces"))

print(f"Training REAL faces: {train_real}")
print(f"Training FAKE faces: {train_fake}")
print(f"Test REAL faces: {test_real}")
print(f"Test FAKE faces: {test_fake}")
print(f"\nTotal: {train_real + train_fake + test_real + test_fake} faces")
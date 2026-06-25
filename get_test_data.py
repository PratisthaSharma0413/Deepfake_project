import os
import requests
from PIL import Image
from io import BytesIO

print("This downloads a small dataset for testing only!")

real_images = [
    "https://thispersondoesnotexist.com/image",
]

fake_images = [
]

print("\nFor a proper dataset, you MUST download from:")
print("   https://www.kaggle.com/datasets/sanikamal/140k-real-and-fake-faces")
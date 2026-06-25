import cv2
import os
from tqdm import tqdm

print("Starting face extraction...")
print("=" * 50)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def process_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    image_files = [f for f in os.listdir(input_folder) 
                   if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(image_files) == 0:
        print(f"No images found in {input_folder}")
        return 0
    
    print(f"Processing {len(image_files)} images from {input_folder}")
    
    saved_count = 0
    for idx, img_file in enumerate(tqdm(image_files)):
        try:
            img_path = os.path.join(input_folder, img_file)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            if len(faces) > 0:
                x, y, w, h = faces[0]
                
                padding = 10
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(img.shape[1] - x, w + 2*padding)
                h = min(img.shape[0] - y, h + 2*padding)
                
                face = img[y:y+h, x:x+w]
                
                if face.size > 0:
                    face = cv2.resize(face, (112, 112))
                    output_path = os.path.join(output_folder, f"face_{saved_count:05d}.jpg")
                    cv2.imwrite(output_path, face)
                    saved_count += 1
                        
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
            continue
    
    print(f"Saved {saved_count} faces from {input_folder}")
    return saved_count

print("\nStarting preprocessing...")
print("-" * 50)

if not os.path.exists("data/train/real"):
    print("ERROR: data/train/real folder not found!")
    print("Please make sure your images are in the right place.")
    exit()

count1 = process_folder(
    "data/train/real", 
    "data/train/real_faces"
)

count2 = process_folder(
    "data/train/fake", 
    "data/train/fake_faces"
)

count3 = process_folder(
    "data/test/real", 
    "data/test/real_faces"
)

count4 = process_folder(
    "data/test/fake", 
    "data/test/fake_faces"
)

print("\n" + "=" * 50)
print("All done! Faces extracted and saved!")
print("Summary:")
print(f"   Training REAL faces: {count1}")
print(f"   Training FAKE faces: {count2}")
print(f"   Test REAL faces: {count3}")
print(f"   Test FAKE faces: {count4}")
print(f"   Total: {count1 + count2 + count3 + count4} faces")
print("\nCheck the '_faces' folders for cropped faces")
import base64
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def encode_image(image_path):
    full_path = os.path.join(BASE_DIR, "dataset", image_path)
    with open(full_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def get_image_id(image_path):
    return os.path.splitext(os.path.basename(image_path))[0]

def prepare_images(image_paths_str):
    paths = [p.strip() for p in image_paths_str.split(";")]
    result = []
    for path in paths:
        try:
            b64 = encode_image(path)
            img_id = get_image_id(path)
            result.append({"id": img_id, "path": path, "b64": b64})
        except Exception as e:
            print(f"Warning: could not load image {path}: {e}")
    return result
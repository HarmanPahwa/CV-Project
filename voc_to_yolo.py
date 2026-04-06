import os
import xml.etree.ElementTree as ET
import shutil
from sklearn.model_selection import train_test_split

images_path = "helmet_dataset/images"
annotations_path = "helmet_dataset/annotations"
output_path = "helmet_dataset_yolo"

# Create YOLO folder structure
for folder in ["train/images", "train/labels", "val/images", "val/labels"]:
    os.makedirs(os.path.join(output_path, folder), exist_ok=True)

class_map = {
    "With Helmet": 0,
    "Without Helmet": 1
}

def convert_bbox(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh

xml_files = [f for f in os.listdir(annotations_path) if f.endswith(".xml")]

train_files, val_files = train_test_split(xml_files, test_size=0.2, random_state=42)

for split, files in [("train", train_files), ("val", val_files)]:
    for xml_file in files:
        tree = ET.parse(os.path.join(annotations_path, xml_file))
        root = tree.getroot()

        filename = root.find("filename").text
        image_src = os.path.join(images_path, filename)

        if not os.path.exists(image_src):
            continue

        shutil.copy(image_src, os.path.join(output_path, f"{split}/images", filename))

        width = int(root.find("size/width").text)
        height = int(root.find("size/height").text)

        # Correct extension handling
        base_name = os.path.splitext(filename)[0]
        label_path = os.path.join(output_path, f"{split}/labels", base_name + ".txt")

        with open(label_path, "w") as f:
            for obj in root.findall("object"):
                class_name = obj.find("name").text

                if class_name not in class_map:
                    continue

                class_id = class_map[class_name]

                xmlbox = obj.find("bndbox")
                xmin = float(xmlbox.find("xmin").text)
                xmax = float(xmlbox.find("xmax").text)
                ymin = float(xmlbox.find("ymin").text)
                ymax = float(xmlbox.find("ymax").text)

                bbox = convert_bbox((width, height), (xmin, xmax, ymin, ymax))
                f.write(f"{class_id} {' '.join(map(str, bbox))}\n")

print("Conversion complete successfully!")

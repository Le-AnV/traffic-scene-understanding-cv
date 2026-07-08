import numpy as np

# Models paths
DEFAULT_MODEL_PATH = "modeling/checkpoints/best_unet_model.pth"

# Preprocessing image size for segmentation
IMAGE_SIZE_SEGMENTATION = (512, 1024)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


CITYSCAPES_COLORS = np.array(
    [
        [128, 64, 128],  # 0: road (Tím)
        [244, 35, 232],  # 1: sidewalk (Hồng)
        [70, 70, 70],  # 2: building (Xám đậm)
        [102, 102, 156],  # 3: wall (Xám xanh)
        [190, 153, 153],  # 4: fence (Nâu nhạt)
        [153, 153, 153],  # 5: pole (Xám)
        [250, 170, 30],  # 6: traffic light (Vàng cam)
        [220, 220, 0],  # 7: traffic sign (Vàng)
        [107, 142, 35],  # 8: vegetation (Xanh lá cây)
        [152, 251, 152],  # 9: terrain (Xanh lá mạ)
        [70, 130, 180],  # 10: sky (Xanh da trời)
        [220, 20, 60],  # 11: person (Đỏ đỏ)
        [255, 0, 0],  # 12: rider (Đỏ tươi)
        [0, 0, 142],  # 13: car (Xanh dương đậm)
        [0, 0, 70],  # 14: truck (Xanh hải quân)
        [0, 60, 100],  # 15: bus (Xanh đậm)
        [0, 80, 100],  # 16: train
        [0, 0, 230],  # 17: motorcycle
        [119, 11, 32],  # 18: bicycle
    ],
    dtype=np.uint8,
)

CITY_SCAPES_CLASS_NAMES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]

import glob
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from configs.dataset_config import DATASETS
from configs.path_config import DATASET_ROOT

# ==========================================================
# Dataset Config
# ==========================================================

DATASET_NAME = "tinyimagenet"

IMG_SIZE = DATASETS[DATASET_NAME]["img_size"]
BATCH_SIZE = DATASETS[DATASET_NAME]["batch_size"]

DATA_DIR = os.path.join(DATASET_ROOT, DATASET_NAME)


# ==========================================================
# Utils
# ==========================================================

def parse_annotation_line(line):
    """
    Parse one line in val_annotations.txt

    Returns
    -------
    filename : str
    class_id : str
    """
    parts = line.strip().split("\t")
    return parts[0], parts[1]


# ==========================================================
# Dataset
# ==========================================================

class TinyImageNetDataset(Dataset):

    def __init__(self,
                 split="val",
                 transform=None):

        self.transform = transform
        self.split = split
        self.data_dir = DATA_DIR

        if split == "train":

            train_dir = os.path.join(self.data_dir, "train")

            class_dirs = glob.glob(os.path.join(train_dir, "*"))

            self.class_to_idx = {
                os.path.basename(folder): idx
                for idx, folder in enumerate(sorted(class_dirs))
            }

            self.samples = []

            for class_name, label in self.class_to_idx.items():

                image_dir = os.path.join(
                    train_dir,
                    class_name,
                    "images"
                )

                for img_file in glob.glob(
                        os.path.join(image_dir, "*.JPEG")):

                    self.samples.append((img_file, label))

        elif split == "val":

            val_dir = os.path.join(self.data_dir, "val")

            annotation_file = os.path.join(
                val_dir,
                "val_annotations.txt"
            )

            with open(annotation_file, "r") as f:
                annotations = f.readlines()

            wnids_file = os.path.join(
                self.data_dir,
                "wnids.txt"
            )

            with open(wnids_file, "r") as f:
                wnids = [line.strip() for line in f]

            self.class_to_idx = {
                wnid: idx
                for idx, wnid in enumerate(sorted(wnids))
            }

            self.samples = []

            for line in annotations:

                filename, class_id = parse_annotation_line(line)

                image_path = os.path.join(
                    val_dir,
                    "images",
                    filename
                )

                label = self.class_to_idx[class_id]

                self.samples.append((image_path, label))

        else:
            raise ValueError(f"Unsupported split: {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ==========================================================
# Transform
# ==========================================================

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


# ==========================================================
# DataLoader
# ==========================================================

def get_dataloader(split="val",
                   shuffle=False,
                   num_workers=4,
                   pin_memory=True):

    transform = train_transform if split == "train" else val_transform

    dataset = TinyImageNetDataset(
        split=split,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return loader

from pathlib import Path
import io
import h5py
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms


def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    # TODO: Read the CSV file.
    metadata = pd.read_csv(path, dtype={"isic_id": str, "patient_id": str}, low_memory=False)
    
    # TODO: Check required columns and missing identifiers.
    id_columns = ["isic_id", "patient_id"] if training else ["isic_id"]
    required = id_columns + (["target"] if training else [])

    missing = [column for column in required if column not in metadata.columns]
    if missing: 
        raise ValueError(f"Missing required columns: {missing}")

    for column in id_columns:
        values = metadata[column]
        empty = values.isna() | (values.fillna("").str.strip() == "")
        if empty.any():
            raise ValueError(f"Column '{column}' has {empty.sum()} missing values")

    if metadata["isic_id"].duplicated().any():
            raise ValueError("Column 'isic_id' contains duplicate values")

        
    # TODO: Check that training targets contain only 0 and 1.
    if training:
        # isin geeft False voor NaN, dus ontbrekende targets worden ook geweigerd.
        if not metadata["target"].isin([0, 1]).all():
            raise ValueError("Training targets must contain only 0 and 1")
        metadata["target"] = metadata["target"].astype(int)

    return metadata


def split_metadata(metadata, seed=42):
    """Return training and validation DataFrames.

    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
        # TODO: Split the data using patient_id as the grouping variable.
        # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.
    n_patients = metadata["patient_id"].nunique()

    # stadaard 5 folds (ongeveer (80/20). Bij weinig patienten of weinig positieve gevallen proberen we ook minder folds
    for n_splits in range(min(5, n_patients), 1, -1):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = splitter.split(metadata, y = metadata["target"], groups=metadata["patient_id"])

        for train_indices, val_indices in folds:
            train = metadata.iloc[train_indices].reset_index(drop=True)
            val = metadata.iloc[val_indices].reset_index(drop=True)

            if train["target"].nunique() != 2 or val["target"].nunique() != 2:
                continue

            # TODO: Check patient overlap and class distributions.
            overlap = set(train["patient_id"]) & set(val["patient_id"])
            if overlap:
                raise RuntimeError(f"{len(overlap)} patients appear in both splits")
            if len(train) + len(val) != len(metadata):
                raise RuntimeError("Not every row belongs to exactly one split")

            return train, val
    raise ValueError("No patient-level split found with both classes in both splits. Each class must occur in at least two different patients.")
    

def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    
    # TODO: Resize the image. --> Maak elke afbeelding even groot
    steps = [transforms.Resize((image_size, image_size))]
    
    # TODO: Apply augmentation only during training  willekeurige variaties helpen tegen overfitting
    if training:
        steps += [
            transforms.RandomHorizontalFlip(), # soms horizontaal spiegelen
            transforms.RandomVerticalFlip(), # soms verticaal spiegelen
            transforms.RandomRotation(degrees=20), # draaien tussen -20 en +20 graden
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1), # Pas helderheid, contrast en verzadiging aan
        ]

    # TODO: Convert to a tensor and normalize.
    steps += [
        transforms.ToTensor(),  # afbeelding omzetten naar tensor 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # normalizeren per kleurenkanaal
    ]
    # alle stappen samenvoegen
    return transforms.Compose(steps)
 

class ISICDataset(Dataset):

    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].
    """



    def __init__(self, metadata, image_path, transform, training=True):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.image_path = Path(image_path)
        self.transform = transform
        self.training = training


    def __len__(self):
        return len(self.metadata)


    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        isic_id = row["isic_id"]

        # TODO: Open the HDF5 file using h5py.File.
        with h5py.File(self.image_path, "r") as hdf5_file:
            raw_bytes = hdf5_file[isic_id][()]
        # TODO: Read the encoded image bytes using isic_id as the key.
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        # Hint: Decode the bytes using io.BytesIO and PIL.Image.
        # TODO: Convert the image to RGB and apply self.transform.
        image = self.transform(image)
        # TODO: Return a dictionary following the contract above.
        item = {"image": image, "isic_id": isic_id}
        if self.training:
            item["target"] = torch.tensor(row["target"], dtype=torch.float32)
        return item
        # Include target only when self.training is True.
        #
        # Use a context manager for the HDF5 file. Do not share an
        # open file handle between DataLoader workers.


if __name__ == "__main__":
    print("dataset.py werkt!")

from pathlib import Path

import torch
from torch.utils.data import Dataset

from idpa.lib.files import read_csv_dataframe


class FashionMnistDataset(Dataset):
    def __init__(self, path: Path) -> None:
        super().__init__()

        df = read_csv_dataframe(path)

        labels = df["label"]
        pixels = df.drop(columns="label")

        self.images = torch.tensor(pixels.to_numpy(), dtype=torch.float32) / 255.0
        self.labels = torch.tensor(labels.to_numpy(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]

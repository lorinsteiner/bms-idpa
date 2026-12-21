from pathlib import Path

import torch
from torch.utils.data import Dataset

from idpa.lib.files import read_csv_dataframe


class FashionMnistDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Fashion-MNIST split loaded from one CSV file into memory.

    Each item is a pair of a flattened image (784 float32 values in [0, 1]) and its
    class index (0-9) as expected by `nn.CrossEntropyLoss`.
    """

    def __init__(self, path: Path) -> None:
        """Load the CSV at `path` once and convert it into image and label tensors."""
        super().__init__()

        df = read_csv_dataframe(path)

        if "label" not in df.columns:
            raise ValueError(
                f"{path} has no 'label' column. It is probably a Git LFS pointer "
                "file instead of the real CSV: install Git LFS and run `git lfs pull`."
            )

        labels = df["label"]
        pixels = df.drop(columns="label")

        self.images = torch.tensor(pixels.to_numpy(), dtype=torch.float32) / 255.0
        self.labels = torch.tensor(labels.to_numpy(), dtype=torch.long)

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the image and label at `index`."""
        return self.images[index], self.labels[index]

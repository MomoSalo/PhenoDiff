import numpy as np
import torch

from torch.utils.data import Dataset


class MolecularDataset(Dataset):

    def __init__(self, path):

        data = np.load(path)

        self.data = torch.from_numpy(data).long()

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        return self.data[idx]
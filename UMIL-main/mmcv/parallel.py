from torch.utils.data.dataloader import default_collate


class DataContainer:
    def __init__(self, data, cpu_only=False):
        self.data = data
        self.cpu_only = cpu_only


def collate(batch, samples_per_gpu=1):
    return default_collate(batch)

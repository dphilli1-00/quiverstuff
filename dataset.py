import h5py
import torch

from quivercrl.dataset.tforms import create_transforms


class CRLDataSet(torch.utils.data.Dataset):
    def __init__(self, indices, labels, args):
        self.indices = indices
        self.labels = labels
        self.filename = args["filename"]
        self.transform = create_transforms(
            tform_dict=args["tforms"],
            coefficient=args["gaussian_noise_coefficient"],
            noise=args['noise'],
            low=args['amp_jitter_min'],
            high=args['amp_jitter_max'],
            upsample_rate=args['temp_jitter_upsample_rate'],
            max_n_cutouts=args['max_n_cutouts'],
            r_max=args['max_ma_radius'],
            normalization_method=args['normalization_method'])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        with h5py.File(self.filename, 'r') as f:
            trace = f['traceTensor'][self.indices[index]]
            features = f['sft'][self.indices[index]]

        trace_i = self.transform(trace)
        trace_j = self.transform(trace)

        trace_i = torch.from_numpy(trace_i)
        trace_j = torch.from_numpy(trace_j)
        features = torch.from_numpy(features)

        trace_i = trace_i.unsqueeze(0).float()
        trace_j = trace_j.unsqueeze(0).float()
        features = features.float()

        label = self.labels[index]
        label = torch.tensor(label).long()

        return trace_i, trace_j, label, features


class MLPDataset(torch.utils.data.Dataset):
    def __init__(
            self, indices, labels, args):
        self.filename = args['filename']
        self.normalization_method = args['normalization_method']
        self.indices = indices
        self.labels = labels
        self.transform = create_transforms(
            tform_dict={}, 
            normalization_method=self.normalization_method)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        with h5py.File(self.filename, 'r') as f:
            trace = f['traceTensor'][self.indices[index]]
            features = f['sft'][self.indices[index]]
        trace = self.transform(trace)
        trace = torch.from_numpy(trace).float()
        features = torch.from_numpy(features).float()
        label = self.labels[index]
        label = torch.tensor(label).long()
        return trace, label, features


class SFTDataset(torch.utils.data.Dataset):
    def __init__(
            self, indices, labels, args):
        self.filename = args['filename']
        self.indices = indices
        self.labels = labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        with h5py.File(self.filename, 'r') as f:
            features = f['sft'][self.indices[index]]
        features = torch.from_numpy(features).float()
        label = self.labels[index]
        label = torch.tensor(label).long()
        return features, label

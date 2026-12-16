"""PyTorch dataset, models and training loop."""
import copy

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .data import IMG_SIZE

CHANNELS = (32, 64, 128, 256)


class Tiles(Dataset):
    def __init__(self, paths, labels, augment=False):
        steps = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
        if augment:
            steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                      transforms.RandomRotation(36)]
        self.transform = transforms.Compose(steps + [transforms.ToTensor()])
        self.paths, self.labels = paths, labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), torch.tensor(self.labels[i], dtype=torch.float32)


def loaders(splits, batch_size=64):
    return {name: DataLoader(Tiles(*data, augment=name == "train"),
                             batch_size=batch_size, shuffle=name == "train")
            for name, data in splits.items()}


def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                         nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*[conv_block(i, o) for i, o in zip((3, *CHANNELS), CHANNELS)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(CHANNELS[-1], 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)  # logits


class HybridViT(nn.Module):
    """Frozen CNN features (4x4 grid = 16 tokens) followed by a transformer encoder."""

    def __init__(self, cnn, dim=128, depth=3, heads=4):
        super().__init__()
        self.backbone = cnn.features.requires_grad_(False)
        self.project = nn.Linear(CHANNELS[-1], dim)
        self.position = nn.Parameter(torch.zeros(1, (IMG_SIZE // 16) ** 2, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(dim, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # keep the frozen batch-norm statistics unchanged
        return self

    def forward(self, x):
        tokens = self.backbone(x).flatten(2).transpose(1, 2)
        tokens = self.encoder(self.project(tokens) + self.position)
        return self.head(tokens.mean(dim=1)).squeeze(1)


def fit(model, data, epochs=10, lr=1e-3, device="cpu"):
    """Train and keep the weights with the lowest validation loss."""
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        losses = {}
        for phase in ("train", "val"):
            training = phase == "train"
            model.train(training)
            total = 0.0
            with torch.set_grad_enabled(training):
                for x, y in data[phase]:
                    x, y = x.to(device), y.to(device)
                    loss = criterion(model(x), y)
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(y)
            losses[phase] = total / len(data[phase].dataset)
        print(f"epoch {epoch:2d} | train {losses['train']:.4f} | val {losses['val']:.4f}")
        if losses["val"] < best_loss:
            best_loss, best_state = losses["val"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, loader, device="cpu"):
    """Probability of 'agri' for every image, in loader order."""
    model.eval().to(device)
    return torch.cat([torch.sigmoid(model(x.to(device))).cpu() for x, _ in loader]).numpy()

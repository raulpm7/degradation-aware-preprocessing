import torch


def load_model(name="cifar10_resnet20"):
    """Load a CNN pretrained on CIFAR-10."""
    model = torch.hub.load(
        "chenyaofo/pytorch-cifar-models", name, pretrained=True, trust_repo=True
    )
    model.eval()
    return model


if __name__ == "__main__":
    model = load_model()
    print(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

import torch


def compute_miou(preds, targets, num_classes):
    """preds: (N, H, W) int64, targets: (N, H, W) int64"""
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for p, t in zip(preds, targets):
        mask = (t >= 0) & (t < num_classes)
        idx = num_classes * t[mask] + p[mask]
        confusion += torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)

    iou_per_class = []
    for c in range(num_classes):
        tp = confusion[c, c].item()
        fp = confusion[:, c].sum().item() - tp
        fn = confusion[c, :].sum().item() - tp
        denom = tp + fp + fn
        iou_per_class.append(tp / denom if denom > 0 else float("nan"))

    valid = [v for v in iou_per_class if not (v != v)]  # filter nan
    return sum(valid) / len(valid) if valid else 0.0

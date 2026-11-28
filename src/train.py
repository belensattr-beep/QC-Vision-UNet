import argparse
import csv
import json
from pathlib import Path
import random
import math

import numpy as np

import torch
from torch.nn.functional import pad
from torch.utils.data import DataLoader, Dataset, Subset

from .annotations import COLORS, write_overlay
from .augment import augment, dilate_scratch
from .dataset import CLASSES, LIGHTS, MODES, Pairs, splits, training_stats, warn_coverage
from .losses import BCEDice
from .metrics import confusion, summarize
from .model import UNet


def full_logits(model, photos):
    height, width = photos.shape[-2:]
    padded = pad(photos, (0, -width % 16, 0, -height % 16), mode="replicate")
    return model(padded)[..., :height, :width]


class Crops(Dataset):
    def __init__(self, pairs, size, mode, dilation, sampling="legacy"):
        self.pairs, self.size = pairs, size
        self.mode, self.dilation = mode, dilation
        self.sampling = sampling
        self.views_by_class = {}
        if sampling == "balanced":
            for index, (piece, _) in enumerate(pairs.views):
                _, masks = pairs.raw(index)
                for channel in np.flatnonzero(masks.any(axis=(1, 2))):
                    by_piece = self.views_by_class.setdefault(int(channel), {})
                    by_piece.setdefault(piece, []).append(index)

    def choose_view(self, index):
        index %= len(self.pairs)
        if self.sampling == "legacy":
            return index, None, None
        if not self.views_by_class or random.random() < 0.2:
            return index, None, False
        channels = tuple(self.views_by_class)
        target = random.choices(channels, weights=[2 if c == 2 else 1 for c in channels])[0]
        pieces = self.views_by_class[target]
        views = random.choice(tuple(pieces.values()))
        return random.choice(views), target, True

    def __len__(self):
        return 8 * len(self.pairs)

    def __getitem__(self, index):
        index, target, want_defect = self.choose_view(index)
        photos, masks = self.pairs.raw(index)
        photos = torch.from_numpy(photos)
        masks = torch.from_numpy(dilate_scratch(masks, self.dilation).astype(np.float32))
        height, width = masks.shape[-2:]
        size = self.size
        padding = (0, max(0, size - width), 0, max(0, size - height))
        photos = pad(photos, padding, mode="replicate")
        masks = pad(masks, padding)
        height, width = masks.shape[-2:]
        foreground = masks.any(dim=0)
        if want_defect is None:
            want_defect = random.random() < 0.7
        focus = foreground if target is None else masks[target].bool()
        positions = focus.nonzero() if want_defect else None
        for _ in range(24):
            if positions is not None and len(positions):
                y, x = positions[random.randrange(len(positions))].tolist()
                top = random.randint(max(0, y-size+1), min(y, height-size))
                left = random.randint(max(0, x-size+1), min(x, width-size))
            else:
                top = random.randint(0, height-size)
                left = random.randint(0, width-size)
            region = (..., slice(top, top+size), slice(left, left+size))
            if bool(foreground[region].any()) == want_defect:
                break
        rng = np.random.default_rng(random.getrandbits(64))
        photos, masks = augment(photos[region].numpy(), masks[region].numpy(), self.mode, rng)
        photos = (photos - self.pairs.mean) / self.pairs.std
        if len(self.pairs.channels) == 2 and self.pairs.single_views:
            if not self.pairs.has_raking(index) or rng.random() < 0.1:
                photos[1] = 0
        return torch.from_numpy(photos), torch.from_numpy(masks)


def epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    counts = torch.zeros(3, 3, dtype=torch.int64)
    loss_total = samples = 0
    with torch.set_grad_enabled(training):
        for photos, masks in loader:
            photos, masks = photos.to(device, non_blocking=loader.pin_memory), masks.to(device, non_blocking=loader.pin_memory)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = full_logits(model, photos)
            loss = loss_fn(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError("Pérdida no finita")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            counts += confusion(logits.detach() >= 0, masks).cpu()
            loss_total += loss.item() * len(photos)
            samples += len(photos)
    return loss_total / samples, summarize(counts)


def main():
    parser = argparse.ArgumentParser(description="Entrenar con pares y máscaras reales")
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", type=int, choices=(8, 16), default=16)
    parser.add_argument("--crop", type=int, choices=(192, 256), default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--sanity", nargs="+", metavar="PIEZA/VISTA")
    parser.add_argument("--augment", choices=("none", "photo", "full"), default="full")
    parser.add_argument("--dilate-scratch", type=int, choices=(0, 3, 5), default=3)
    parser.add_argument("--smooth", type=float, default=1e-6)
    parser.add_argument("--pos-weight-cap", type=float, default=50)
    parser.add_argument("--norm", choices=("auto", "batch", "group"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--sampling", choices=("legacy", "balanced"), default="legacy",
                        help="balanced dirige recortes a clases específicas, con prioridad para rayadura")
    parser.add_argument("--extra-diffuse", type=Path,
                        help="Manifiesto JSON de fotografías difusas anotadas, solo para entrenamiento")
    args = parser.parse_args()
    if args.extra_diffuse and (args.mode == "raking" or args.sanity):
        parser.error("--extra-diffuse requiere entrenamiento principal con entrada difusa")
    if args.workers < 0 or not math.isfinite(args.pos_weight_cap) or args.pos_weight_cap < 1:
        parser.error("Workers debe ser no negativo y pos-weight-cap debe ser finito y al menos 1")
    if not math.isfinite(args.smooth) or args.smooth <= 0:
        parser.error("Smooth debe ser positivo y finito")
    if args.sanity:
        args.augment, args.dilate_scratch = "none", 0
    if min(args.batch, args.epochs, args.patience) < 1:
        parser.error("Batch, épocas y paciencia deben ser positivos")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    groups = splits(args.root / "splits.json")
    channels = MODES[args.mode]
    train = Pairs(args.root, groups["train"], channels)
    extra = []
    if args.extra_diffuse:
        extra = json.loads(args.extra_diffuse.read_text(encoding="utf-8"))
        held_out = {piece.casefold() for group in ("val", "test") for piece in groups[group]}
        for item in extra:
            if item["piece"].casefold() in held_out:
                parser.error("Una pieza adicional figura en validación o prueba")
            train.add_diffuse_view(item["piece"], item["view"], args.root / item["photo"],
                                   [args.root / item["masks"][label] for label in CLASSES])
        print("Vistas difusas adicionales:", len(extra), flush=True)
    loader_options = dict(num_workers=args.workers, pin_memory=device == "cuda",
                          persistent_workers=args.workers > 0)
    if args.cache:
        train.enable_cache(args.workers + 1)
    mean, std, weights, positives = training_stats(train, args.pos_weight_cap)
    warn_coverage(positives, "train")
    print("Píxeles positivos de entrenamiento", dict(zip(CLASSES, positives)))
    train.set_stats(mean, std)
    if args.sanity:
        views = {"/".join(view): i for i, view in enumerate(train.views)}
        if not (1 <= len(set(args.sanity)) == len(args.sanity) <= 2) or any(
            view not in views for view in args.sanity
        ):
            parser.error("Sanity check requiere una o dos vistas reales distintas de train")
        indices = [views[name] for name in args.sanity]
        if not any(train.raw(index)[1].any() for index in indices):
            parser.error("El sanity check requiere al menos un defecto anotado")
        training = validation = DataLoader(Subset(train, indices), batch_size=1)
    else:
        val = Pairs(args.root, groups["val"], channels)
        val.set_stats(mean, std)
        if args.cache:
            val.enable_cache(args.workers + 1)
        val_positive = sum(val.raw(i)[1].sum((1, 2)) for i in range(len(val)))
        warn_coverage(val_positive, 'val')
        training = DataLoader(Crops(train, args.crop, args.augment, args.dilate_scratch, args.sampling),
                              batch_size=args.batch, shuffle=True, **loader_options,
                              generator=torch.Generator().manual_seed(args.seed))
        validation = DataLoader(val, batch_size=1, **loader_options,
                                generator=torch.Generator().manual_seed(args.seed + 1))
    tail = len(training.dataset) % args.batch
    auto_group = bool(args.sanity) or args.batch < 4 or 0 < tail < 4
    config = dict(in_channels=len(channels), base=args.base,
                  group_norm=args.norm == 'group' or (args.norm == 'auto' and auto_group))
    model = UNet(**config).to(device)
    loss_fn = BCEDice(torch.from_numpy(weights), args.smooth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = vars(args) | {"model": config, "mean": mean, "std": std, "weights": weights.tolist(),
                             "splits": groups, "resolved_device": device, "learning_rate": 1e-3,
                             "extra_diffuse_views": extra, "weight_decay": 1e-4, "loss": "0.5 BCEWithLogits + 0.5 Soft Dice"}
    (args.output / "config.json").write_text(json.dumps(settings, default=str, indent=2), encoding="utf-8")
    best, stale = -1, 0
    print("Parámetros", sum(p.numel() for p in model.parameters()))
    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        metrics = ("dice", "iou", "precision", "recall", "fp", "fn")
        writer.writerow(["epoch", "train_loss", "val_loss", *[f"{phase}_{c}_{metric}"
                         for phase in ("train", "val") for metric in metrics for c in CLASSES]])
        for number in range(1, args.epochs + 1):
            train_loss, train_report = epoch(model, training, loss_fn, device, optimizer)
            val_loss, val_report = epoch(model, validation, loss_fn, device)
            val_dice = val_report['dice']
            writer.writerow([number, train_loss, val_loss, *[value for report in (train_report, val_report)
                             for metric in metrics for value in report[metric]]])
            handle.flush()
            print(number, train_loss, val_loss, val_dice, flush=True)
            defined = [x for channel, x in enumerate(val_dice)
                       if x is not None and (args.sanity or val_positive[channel] > 0)]
            score = sum(defined) / len(defined) if defined else 0
            scheduler.step()
            checkpoint = {"model": model.state_dict(), "config": config, "mean": mean, "std": std,
                          "mode": args.mode, "splits": groups, "epoch": number,
                          "sanity": bool(args.sanity), "extra_diffuse_views": extra,
                          "raking_dropout": 0.1 if extra and args.mode == "both" else 0.0}
            torch.save(checkpoint, args.output / "last.pt")
            if score > best:
                best, stale = score, 0
                torch.save(checkpoint, args.output / "best.pt")
            else:
                stale += 1
                if not args.sanity and stale >= args.patience:
                    break
    if args.sanity:
        sanity_overlays(model, train, indices, args.output, device)


def sanity_overlays(model, train, indices, output, device):
    model.eval()
    with torch.inference_mode():
        for index in indices:
            piece, view = train.views[index]
            photos, masks = train[index]
            raw, _ = train.raw(index)
            prediction = full_logits(model, photos[None].to(device))[0].cpu() >= 0
            folder = output / "sanity" / piece / view
            folder.mkdir(parents=True)
            for light_index, photo in zip(train.channels, raw):
                light = LIGHTS[light_index]
                for label, color, pred, target in zip(CLASSES, COLORS, prediction.numpy(), masks.numpy()):
                    write_overlay(folder / f"{light}_{label}_anotada.png", photo, target.astype(bool),
                                  color, f"{label} anotada")
                    write_overlay(folder / f"{light}_{label}_ajuste.png", photo, pred,
                                  color, f"{label} ajuste de cordura")


if __name__ == "__main__":
    main()


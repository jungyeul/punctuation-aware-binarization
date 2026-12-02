"""BERT + MLP head-child predictor trained from dependency-supervised constituents."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

if __package__:
    from .supervision import feature_key, fingerprint
else:
    from supervision import feature_key, fingerprint


class HeadModel(nn.Module):
    def __init__(self, backbone, classes):
        super().__init__()
        self.bert = AutoModel.from_pretrained(backbone)
        self.drop = nn.Dropout(0.3)
        self.mlp = nn.Sequential(nn.Linear(self.bert.config.hidden_size, 256),
                                 nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, classes))

    def forward(self, inputs, widths):
        output = self.bert(**inputs)
        logits = self.mlp(self.drop(output.pooler_output))
        invalid = torch.arange(logits.shape[-1], device=logits.device)[None, :] >= widths[:, None]
        return logits.masked_fill(invalid, float("-inf"))


class HeadData(Dataset):
    def __init__(self, path, strict=False):
        self.rows = []
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if len(row["children"]) > 1 and row["head_position"] is not None:
                    if not strict or row["strict_sentence"]:
                        self.rows.append((row["parent"], row["children"], row["head_position"] - 1))
        if not self.rows:
            raise ValueError(f"No supervised constituents: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collator(tokenizer, maximum_length):
    def collate(rows):
        parents, children, labels = zip(*rows)
        inputs = tokenizer(list(parents), [" ".join(items) for items in children],
                           padding=True, truncation=True, max_length=maximum_length, return_tensors="pt")
        return inputs, torch.tensor([len(items) for items in children]), torch.tensor(labels)
    return collate


def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, count = 0., 0, 0
    with torch.no_grad():
        for inputs, widths, labels in loader:
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels, widths = labels.to(device), widths.to(device)
            logits = model(inputs, widths)
            loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(-1) == labels).sum().item()
            count += len(labels)
    return dict(nodes=count, accuracy=correct / count, loss=loss_sum / count)


def save_atomic(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        if args.memory_gib:
            device_index = torch.device(args.device).index or 0
            fraction = args.memory_gib * 1024 ** 3 / torch.cuda.get_device_properties(device_index).total_memory
            torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    datasets = {split: HeadData(args.prepared / (split + ".heads.jsonl"), args.strict_sentence)
                for split in ("train", "dev", "test")}
    max_width = max(len(row[1]) for dataset in datasets.values() for row in dataset.rows)
    classes = max(49, max_width)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    truncations = {}
    for split, dataset in datasets.items():
        unique = {(parent, tuple(children)) for parent, children, _ in dataset.rows}
        truncations[split] = sum(len(tokenizer(parent, " ".join(children))["input_ids"]) > args.max_length
                                 for parent, children in unique)
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                collate_fn=collator(tokenizer, args.max_length))
               for split, dataset in datasets.items()}
    model = HeadModel(args.backbone, classes).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, len(loaders["train"]) * args.epochs)
    config = dict(backbone=args.backbone, classes=classes, max_length=args.max_length,
                  seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  supervision="strict_sentence" if args.strict_sentence else "unique_constituent",
                  labels="original parent and child labels, including functional suffixes",
                  prepared_hashes={split: fingerprint(args.prepared / (split + ".heads.jsonl"))
                                   for split in datasets},
                  unique_structures_truncated=truncations)
    last = args.output / "last.pt"
    start, best, history = 0, float("inf"), []
    if last.exists():
        saved = torch.load(last, map_location=args.device, weights_only=False)
        if saved["config"] != config:
            raise ValueError("Existing checkpoint has a different configuration or data")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start, best, history = saved["epoch"], saved["best_dev_loss"], saved["history"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for epoch in range(start, args.epochs):
        model.train()
        loss_sum, count = 0., 0
        for batch, (inputs, widths, labels) in enumerate(loaders["train"], 1):
            inputs = {key: value.to(args.device) for key, value in inputs.items()}
            labels, widths = labels.to(args.device), widths.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(inputs, widths), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            count += len(labels)
            if batch == 1 or batch % 200 == 0:
                print(json.dumps(dict(epoch=epoch+1, batch=batch, batches=len(loaders["train"]),
                                      loss=loss.item())), flush=True)
        dev = evaluate(model, loaders["dev"], args.device)
        history.append(dict(epoch=epoch + 1, train_loss=loss_sum/count, dev=dev))
        if dev["loss"] < best:
            best = dev["loss"]
            save_atomic(dict(config=config, model=model.state_dict(), epoch=epoch + 1, dev=dev),
                        args.output / "bert.pt")
        save_atomic(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), epoch=epoch + 1, best_dev_loss=best,
                         history=history, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else []), last)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(history[-1]), flush=True)
    saved = torch.load(args.output / "bert.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(saved["model"])
    result = dict(best_epoch=saved["epoch"], completed_epochs=args.epochs, dev=saved["dev"],
                  test=evaluate(model, loaders["test"], args.device))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


class Predictor:
    def __init__(self, path, device="cpu", memory_gib=None):
        if device.startswith("cuda") and memory_gib:
            index = torch.device(device).index or 0
            total = torch.cuda.get_device_properties(index).total_memory
            torch.cuda.set_per_process_memory_fraction(memory_gib * 1024 ** 3 / total, index)
        saved = torch.load(path, map_location=device, weights_only=False)
        self.config, self.device = saved["config"], device
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["backbone"])
        self.model = HeadModel(self.config["backbone"], self.config["classes"]).to(device)
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.cache = {}
        self.truncated = 0

    def precompute(self, paths, batch_size=32):
        structures = {}
        for path in paths:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if len(row["children"]) > 1:
                        key = feature_key(row["parent"], row["children"])
                        structures[key] = row["parent"], row["children"]
        keys = sorted(structures)
        for offset in range(0, len(keys), batch_size):
            batch_keys = keys[offset:offset+batch_size]
            pairs = [structures[key] for key in batch_keys]
            if any(len(children) > self.config["classes"] for _, children in pairs):
                raise ValueError("Constituent arity exceeds checkpoint class inventory")
            self.truncated += sum(len(self.tokenizer(parent, " ".join(children))["input_ids"]) >
                                  self.config["max_length"] for parent, children in pairs)
            inputs = self.tokenizer([p for p, _ in pairs], [" ".join(c) for _, c in pairs],
                                    truncation=True, max_length=self.config["max_length"],
                                    padding=True, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            widths = torch.tensor([len(c) for _, c in pairs], device=self.device)
            with torch.no_grad():
                predictions = self.model(inputs, widths).argmax(-1).cpu().tolist()
            self.cache.update({key: position+1 for key, position in zip(batch_keys, predictions)})

    def predict(self, parent, children):
        key = feature_key(parent, children)
        if key not in self.cache:
            raise ValueError("Predictor cache is missing a structure")
        return self.cache[key], "bert"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--strict-sentence", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()

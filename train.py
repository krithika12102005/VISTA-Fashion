"""Train, then report AUC and fill-in-the-blank accuracy. Use --eval to test."""
import argparse
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from data import Sampler, load, split_outfits
from model import Compatibility, load_model, score, to_batch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cosine_scorer(outfits, emb):
    """Baseline with no training: average similarity between all pairs."""
    result = []
    for o in outfits:
        v = emb[o]
        sims = v @ v.T
        result.append((sims.sum() - np.trace(sims)) / (len(o) * (len(o) - 1)))
    return np.array(result)


def make_tests(items, outfits, seed=123):
    """Fixed questions, so every model is judged on the same ones."""
    s = Sampler(items, outfits, seed)
    compat = outfits + [s.corrupt_all(o) for o in outfits]
    labels = [1] * len(outfits) + [0] * len(outfits)
    questions = [s.fitb(o) for o in outfits]
    return compat, labels, questions


def evaluate(scorer, tests):
    compat, labels, questions = tests
    auc = roc_auc_score(labels, scorer(compat))
    filled = [context + [c] for context, choices in questions for c in choices]
    fitb = (scorer(filled).reshape(-1, 4).argmax(1) == 0).mean()
    return float(auc), float(fitb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval", action="store_true", help="score the test split")
    args = parser.parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    emb, items = load()
    train, valid, test = split_outfits(items)
    print(f"outfits: train {len(train)}, valid {len(valid)}, test {len(test)}")

    if args.eval:
        tests = make_tests(items, test)
        model = load_model(device=DEVICE)
        print("cosine baseline  AUC %.3f  FITB %.3f"
              % evaluate(lambda o: cosine_scorer(o, emb), tests))
        print("transformer      AUC %.3f  FITB %.3f"
              % evaluate(lambda o: score(model, o, emb, DEVICE), tests))
        return

    valid_tests = make_tests(items, valid)
    sampler = Sampler(items, train)
    model = Compatibility().to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        total = 0.0
        steps = range(0, len(train), args.batch)
        for s in steps:
            good = train[s:s + args.batch]
            # Half the negatives are fully random, half have one wrong item.
            bad = [sampler.corrupt_all(o) if random.random() < .5
                   else sampler.corrupt_one(o) for o in good]
            x, p = to_batch(good + bad, emb, DEVICE)
            y = torch.tensor([1.] * len(good) + [0.] * len(bad), device=DEVICE)
            loss = loss_fn(model(x, p), y)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += loss.item()
        schedule.step()
        auc, fitb = evaluate(lambda o: score(model, o, emb, DEVICE), valid_tests)
        print(f"epoch {epoch:2d} loss {total / len(steps):.3f} "
              f"valid AUC {auc:.3f} FITB {fitb:.3f}")
        if auc + fitb > best:
            best = auc + fitb
            torch.save(model.state_dict(), "model.pt")
            print("   saved model.pt")


if __name__ == "__main__":
    main()

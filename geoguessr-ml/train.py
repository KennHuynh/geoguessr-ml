"""Train + evaluate. Phase 1 = feature extraction (backbone frozen, head trained).
Phase 2 (optional, --ft-epochs>0) = fine-tuning: unfreeze layer4, REDUCED learning rate.
Examples:
  python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --max-images 20000
  python train.py ... --head linear --ft-epochs 0     # baseline: softmax regression on frozen features
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from geo import data, regions, metrics, model as M

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--max-images", type=int, default=20000); ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--head", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--head-epochs", type=int, default=8); ap.add_argument("--ft-epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=1e-4); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--no-aug", action="store_true"); ap.add_argument("--unfreeze-from", choices=["layer4", "layer3"], default="layer4"); ap.add_argument("--label-smoothing", type=float, default=0.0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs/exp"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    df = data.build_index(a.image_root, a.csv, a.max_images, a.seed)
    tr, va, te = data.split_by_location(df, seed=a.seed)
    print(f"images: train {len(tr)}  val {len(va)}  test {len(te)}")
    k = min(a.k, len(tr) // 5)
    reg = regions.Regions(k, a.seed).fit(tr.latitude.values, tr.longitude.values)
    ytr, yva, yte = (reg.predict(d.latitude.values, d.longitude.values) for d in (tr, va, te))
    np.save(out / "region_centers.npy", np.stack([reg.center_lat, reg.center_lon], 1))
    # region -> most common country (for country-level accuracy)
    region_country = pd.Series(tr.country.values).groupby(ytr).agg(lambda s: s.mode().iat[0]).reindex(range(k)).fillna("?").values

    mk = lambda d, y, train: DataLoader(data.GeoDataset(d, y, train and not a.no_aug), a.batch_size, shuffle=train,
                                        num_workers=a.workers, pin_memory=dev == "cuda")
    ltr, lva, lte = mk(tr, ytr, True), mk(va, yva, False), mk(te, yte, False)

    net = M.build_model(k, a.head, not a.no_pretrained).to(dev)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    def set_mode(train):
        net.train(train)
        for m in net["backbone"].modules():  # keep BatchNorm of frozen layers in eval mode
            if isinstance(m, nn.BatchNorm2d) and not next(m.parameters()).requires_grad: m.eval()

    def run_epoch(loader, opt=None):
        set_mode(opt is not None); tot = n = corr = 0
        with torch.set_grad_enabled(opt is not None):
            for x, y in loader:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast(dev, enabled=dev == "cuda"):
                    lo = M.forward(net, x); loss = crit(lo, y)
                if opt:
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tot += loss.item() * len(y); n += len(y); corr += (lo.argmax(1) == y).sum().item()
        return tot / n, corr / n

    history, best = [], (1e9, None)
    def phase(name, epochs, opt):
        nonlocal best
        bad = 0
        for ep in range(epochs):
            t = time.time(); trl, tra = run_epoch(ltr, opt); val, vaa = run_epoch(lva)
            history.append(dict(phase=name, epoch=ep, train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa))
            print(f"[{name}] ep{ep} train {trl:.3f}/{tra:.3f}  val {val:.3f}/{vaa:.3f}  ({time.time()-t:.0f}s)")
            if val < best[0]:
                best, bad = (val, {k_: v.clone() for k_, v in net.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= a.patience: print("early stopping"); break   # early stopping on validation loss

    def test_eval():
        set_mode(False); preds = []
        with torch.no_grad():
            for x, _ in lte: preds.append(M.forward(net, x.to(dev)).argmax(1).cpu().numpy())
        return metrics.report(yte, np.concatenate(preds), te.latitude.values, te.longitude.values,
                              reg, region_country, te.country.values)

    res, cms = {}, {}
    M.freeze_backbone(net)
    phase("extract", a.head_epochs, torch.optim.Adam(net["head"].parameters(), a.lr, weight_decay=a.weight_decay))
    net.load_state_dict(best[1]); torch.save(net.state_dict(), out / "model_extract.pt")
    res["extract"], cms["extract"] = test_eval()          # test result for feature extraction alone
    if a.ft_epochs > 0:
        best = (1e9, None)
        bb_params = M.unfreeze_top(net, a.unfreeze_from)
        opt = torch.optim.Adam([{"params": bb_params, "lr": a.lr / 100},   # reduced LR
                                {"params": net["head"].parameters(), "lr": a.lr / 10}], weight_decay=a.weight_decay)
        phase("finetune", a.ft_epochs, opt)
        net.load_state_dict(best[1]); torch.save(net.state_dict(), out / "model_finetune.pt")
        res["finetune"], cms["finetune"] = test_eval()    # test result after fine-tuning
    final = "finetune" if a.ft_epochs > 0 else "extract"
    torch.save(torch.load(out / f"model_{final}.pt"), out / "model.pt")
    # baseline: always guess the most common training region
    maj = np.full_like(yte, np.bincount(ytr).argmax())
    base, _ = metrics.report(yte, maj, te.latitude.values, te.longitude.values, reg)
    json.dump({"args": vars(a), "test": res[final], "test_by_phase": res, "majority_baseline": base, "history": history},
              open(out / "results.json", "w"), indent=2)
    for name, r in res.items(): print("TEST", name, json.dumps(r, indent=1))
    print("MAJORITY BASELINE", json.dumps(base, indent=1))
    cm = cms[final]
    if cm: pd.DataFrame(cm[1], index=cm[0], columns=cm[0]).to_csv(out / "country_confusion.csv")


if __name__ == "__main__":
    main()

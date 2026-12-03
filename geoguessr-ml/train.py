"""Train + evaluate. Phase 1 = feature extraction (backbone frozen, head trained).
Phase 2 (optional, --ft-epochs>0) = fine-tuning: unfreeze the top of the backbone, REDUCED learning rate.
Examples:
  python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --max-images 20000
  python train.py ... --head linear --ft-epochs 0     # baseline: softmax regression on frozen features
  # improved recipe (CLIP backbone, cached features, geo-aware loss, cosine LR, TTA):
  python train.py ... --backbone streetclip --cache-features --head-epochs 30 --ft-epochs 3 \\
      --geo-smoothing-km 150 --sched cosine --strong-aug --tta --select-by score
With no new flags the behaviour is the same as the original script (ResNet-50, Adam, constant LR).
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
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
    # ---- accuracy improvements (all off by default so old commands reproduce old results) ----
    ap.add_argument("--backbone", type=M.check_backbone, default="resnet50",
                    help=f"one of {M.BACKBONES}, or several joined with + (e.g. streetclip+siglip-so400m: concatenated "
                         "frozen features, needs --cache-features --ft-epochs 0). Non-ResNet ones need `pip install transformers`")
    ap.add_argument("--clip-blocks", type=int, default=4, help="CLIP fine-tuning: number of top transformer blocks to unfreeze")
    ap.add_argument("--ft-lr", type=float, default=None, help="backbone LR during fine-tuning (default lr/100)")
    ap.add_argument("--cache-features", action="store_true",
                    help="phase 1: embed every image ONCE with the frozen backbone and train the head on the cached "
                         "vectors (10-50x faster per epoch, so the head can train for many more epochs)")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--geo-smoothing-km", type=float, default=0.0,
                    help="haversine label smoothing: soft target over regions ~ exp(-distance(true GPS, centre)/tau). "
                         "0 = off. Neighbouring regions get partial credit, so near-misses are penalised less")
    ap.add_argument("--sched", choices=["none", "cosine"], default="none", help="per-step LR schedule (cosine = warmup + cosine decay, AdamW)")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--strong-aug", action="store_true", help="stronger (flip-free) training augmentation")
    ap.add_argument("--tta", action="store_true", help="test-time augmentation: average over 6 views (full + 5 crops)")
    ap.add_argument("--select-by", choices=["loss", "score"], default="loss",
                    help="early stopping / best checkpoint on val loss (old) or val GeoGuessr score")
    ap.add_argument("--refine-topn", type=int, default=10, help="candidates for the min-expected-distance guess")
    # ---- round 2 ----
    ap.add_argument("--hidden", type=int, default=512, help="MLP head hidden width (raise for large --k)")
    ap.add_argument("--extra-image-root", default=None,
                    help="more images used for TRAINING ONLY (e.g. extra OSV-5M shards in a separate folder). The val/test "
                         "split is unchanged; extra photos in any 1-degree tile that holds a val/test photo are dropped")
    ap.add_argument("--extra-csv", default=None, help="metadata for --extra-image-root (default: --csv)")
    ap.add_argument("--extra-max-images", type=int, default=None)
    ap.add_argument("--knn", type=int, default=0,
                    help="retrieval refinement (needs --cache-features): among training photos in the top --knn-cells "
                         "predicted regions, take the K most similar embeddings and guess the GPS point of the one with the "
                         "most similar-and-nearby neighbours, instead of a region centre. 0 = off")
    ap.add_argument("--knn-cells", type=int, default=5)
    ap.add_argument("--knn-temp", type=float, default=0.05, help="softmax temperature on cosine similarity for neighbour weights")
    ap.add_argument("--no-checkpoints", action="store_true", help="don't write .pt files (CLIP ones are 1.2 GB) - for sweeps")
    # ---- round 3: country accuracy ----
    ap.add_argument("--country-epochs", type=int, default=0,
                    help="train a dedicated country classifier on the cached features (needs --cache-features) and blend "
                         "it with the region model's country probabilities; blend weight picked on val. 0 = off")
    ap.add_argument("--country-hidden", type=int, default=1024)
    a = ap.parse_args()
    if "+" in a.backbone and (not a.cache_features or a.ft_epochs > 0):
        ap.error("a combined backbone needs --cache-features and --ft-epochs 0")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    df = data.build_index(a.image_root, a.csv, a.max_images, a.seed)
    tr, va, te = data.split_by_location(df, seed=a.seed)
    if a.extra_image_root:   # extra TRAINING photos; keep val/test untouched and leak-free
        tile = lambda d: np.floor(d.latitude).astype(int).astype(str) + "_" + np.floor(d.longitude).astype(int).astype(str)
        ex = data.build_index(a.extra_image_root, a.extra_csv or a.csv, a.extra_max_images, a.seed)
        n0 = len(ex); held = set(tile(va)) | set(tile(te))
        ex = ex[~ex.id.isin(df.id) & ~tile(ex).isin(held)].reset_index(drop=True)
        print(f"extra training images: {len(ex)} of {n0} kept (rest share a tile with val/test or are duplicates)")
    else:
        ex = df.iloc[:0]
    n_main = len(tr); tr = pd.concat([tr, ex], ignore_index=True)
    print(f"images: train {len(tr)}  val {len(va)}  test {len(te)}")
    k = min(a.k, len(tr) // 5)
    reg = regions.Regions(k, a.seed).fit(tr.latitude.values, tr.longitude.values)
    ytr, yva, yte = (reg.predict(d.latitude.values, d.longitude.values) for d in (tr, va, te))
    np.save(out / "region_centers.npy", np.stack([reg.center_lat, reg.center_lon], 1))
    # region -> most common country (for country-level accuracy)
    region_country = pd.Series(tr.country.values).groupby(ytr).agg(lambda s: s.mode().iat[0]).reindex(range(k)).fillna("?").values
    countries = np.array(sorted(tr.country.astype(str).unique()))
    c_index = {c: i for i, c in enumerate(countries)}
    cidx = lambda d: np.array([c_index.get(str(c), -1) for c in d.country.values])
    rc_dist = np.zeros((k, len(countries)), np.float32)
    np.add.at(rc_dist, (ytr, cidx(tr)), 1); rc_dist /= rc_dist.sum(1, keepdims=True).clip(1)
    last_probs = {}
    center_dist = metrics.center_distances(reg.center_lat, reg.center_lon)
    c_lat = torch.tensor(np.radians(reg.center_lat), dtype=torch.float32, device=dev)
    c_lon = torch.tensor(np.radians(reg.center_lon), dtype=torch.float32, device=dev)

    size, mean, std = M.backbone_info(M.parts(a.backbone)[0])
    tf_train = data.make_transform(not a.no_aug, size, mean, std, strong=a.strong_aug)
    tf_eval = data.make_transform(False, size, mean, std)
    mk = lambda d, y, train, tf, bs=a.batch_size: DataLoader(data.GeoDataset(d, y, train, tf), bs, shuffle=train,
                                                            num_workers=a.workers, pin_memory=dev == "cuda",
                                                            persistent_workers=a.workers > 0)
    ltr, lva = mk(tr, ytr, True, tf_train), mk(va, yva, False, tf_eval)
    lte = mk(te, yte, False, data.make_tta_transform(size, mean, std) if a.tta else tf_eval,
             max(1, a.batch_size // 6) if a.tta else a.batch_size)

    net = M.build_model(k, a.head, not a.no_pretrained, a.backbone, a.hidden).to(dev)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    def dist_km(lat, lon):  # (B,) true coords in degrees -> (B, k) haversine distance to every centre
        la, lo = torch.deg2rad(lat.float())[:, None], torch.deg2rad(lon.float())[:, None]
        h = torch.sin((c_lat - la) / 2) ** 2 + torch.cos(la) * torch.cos(c_lat) * torch.sin((c_lon - lo) / 2) ** 2
        return 2 * 6371.0 * torch.asin(torch.sqrt(h.clamp(0, 1)))

    def loss_fn(logits, y, lat, lon):
        logits = logits.float()
        if a.geo_smoothing_km > 0:
            target = F.softmax(-dist_km(lat, lon) / a.geo_smoothing_km, 1)
            return -(target * F.log_softmax(logits, 1)).sum(1).mean()
        return F.cross_entropy(logits, y, label_smoothing=a.label_smoothing)

    def set_mode(train):
        net.train(train)
        for m in net["backbone"].modules():  # keep BatchNorm of frozen layers in eval mode
            if isinstance(m, nn.BatchNorm2d) and not next(m.parameters()).requires_grad: m.eval()

    def run_epoch(loader, model_fn, opt=None, sched=None):
        set_mode(opt is not None); tot = n = corr = score = 0
        with torch.set_grad_enabled(opt is not None):
            for x, y, lat, lon in loader:
                x, y, lat, lon = x.to(dev, non_blocking=True), y.to(dev), lat.to(dev), lon.to(dev)
                with torch.autocast(dev, enabled=dev == "cuda"):
                    lo = model_fn(x)
                loss = loss_fn(lo, y, lat, lon)
                if opt:
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    if sched: sched.step()
                pred = lo.argmax(1)
                tot += loss.item() * len(y); n += len(y); corr += (pred == y).sum().item()
                score += (5000 * torch.exp(-dist_km(lat, lon).gather(1, pred[:, None])[:, 0] / 1492.7)).sum().item()
        return tot / n, corr / n, score / n

    def make_opt(groups, epochs, steps_per_epoch):
        if a.sched == "none":
            return torch.optim.Adam(groups, weight_decay=a.weight_decay), None
        opt = torch.optim.AdamW(groups, weight_decay=max(a.weight_decay, 0.01))
        total = max(1, epochs * steps_per_epoch); warm = int(a.warmup_frac * total)
        f = lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)

    history, best = [], (-1e18, None)
    def phase(name, epochs, opt, sched, train_loader, val_loader, model_fn):
        nonlocal best
        bad = 0
        for ep in range(epochs):
            t = time.time()
            trl, tra, _ = run_epoch(train_loader, model_fn, opt, sched); val, vaa, vas = run_epoch(val_loader, model_fn)
            history.append(dict(phase=name, epoch=ep, train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa, val_score=vas))
            print(f"[{name}] ep{ep} train {trl:.3f}/{tra:.3f}  val {val:.3f}/{vaa:.3f} score {vas:.0f}  ({time.time()-t:.0f}s)", flush=True)
            crit = -val if a.select_by == "loss" else vas
            if crit > best[0]:
                best, bad = (crit, {k_: v.detach().clone() for k_, v in net.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= a.patience: print("early stopping"); break   # early stopping on validation metric

    def test_eval(feats=None):
        """feats: cached test embeddings (n, views, d) -> evaluate the head only (frozen backbone)."""
        set_mode(False); probs = []
        with torch.no_grad():
          if feats is not None:
            for i in range(0, len(feats), 1024):
                f = feats[i:i + 1024].to(dev); b, v = f.shape[:2]
                probs.append(net["head"](f.flatten(0, 1)).float().softmax(1).view(b, v, -1).mean(1).cpu().numpy())
          else:
            for x, *_ in lte:
                x = x.to(dev)
                with torch.autocast(dev, enabled=dev == "cuda"):
                    if x.dim() == 5:   # TTA: (B, views, C, H, W) -> average the softmax over views
                        b, v = x.shape[:2]
                        p = M.forward(net, x.flatten(0, 1)).float().softmax(1).view(b, v, -1).mean(1)
                    else:
                        p = M.forward(net, x).float().softmax(1)
                probs.append(p.cpu().numpy())
        probs = np.concatenate(probs); pred = probs.argmax(1)
        r, cm = metrics.report(yte, pred, te.latitude.values, te.longitude.values, reg, region_country, te.country.values)
        # country by summing region probabilities: p(country) = sum_r p(r) * share of country in region r (train)
        r["country_accuracy_marg"] = float((countries[(probs @ rc_dist).argmax(1)] == te.country.values).mean())
        last_probs["test"] = probs
        ref = metrics.min_expected_distance_guess(probs, center_dist, a.refine_topn)
        r2, _ = metrics.report(yte, pred, te.latitude.values, te.longitude.values, reg, guess=ref)
        r.update({f"refined_{key}": r2[key] for key in r2 if key.endswith("km") or key == "geoguessr_score"})
        if feats is not None and a.knn > 0:
            glat, glon = knn_guess(feats.mean(1), probs)
            r3, _ = metrics.report(yte, pred, te.latitude.values, te.longitude.values, reg, guess_latlon=(glat, glon))
            r.update({f"knn_{key}": r3[key] for key in r3 if key.endswith("km") or key == "geoguessr_score"})
        return r, cm

    @torch.no_grad()
    def knn_guess(test_emb, probs):
        """Retrieval refinement inside the predicted regions (cf. PIGEON / OSV-5M baselines)."""
        T = F.normalize(train_emb.to(dev).half(), dim=1)
        tcell = torch.as_tensor(ytr, device=dev).long()
        tlat = torch.tensor(tr.latitude.values, device=dev, dtype=torch.float32)
        tlon = torch.tensor(tr.longitude.values, device=dev, dtype=torch.float32)
        P = torch.as_tensor(probs, device=dev)
        out_lat, out_lon = [], []
        for i in range(0, len(test_emb), 256):
            q = F.normalize(test_emb[i:i + 256].to(dev).half(), dim=1)
            sim = (q @ T.T).float()                                         # (b, Ntrain)
            allowed = torch.zeros(len(q), k, dtype=torch.bool, device=dev)
            allowed.scatter_(1, P[i:i + 256].topk(min(a.knn_cells, k), 1).indices, True)
            sim = sim.masked_fill(~allowed[:, tcell], float("-inf"))
            s, idx = sim.topk(min(a.knn, sim.shape[1]), 1)                   # (b, K)
            valid = torch.isfinite(s)
            w = torch.softmax(s / a.knn_temp, 1) * valid
            la, lo = torch.deg2rad(tlat[idx]), torch.deg2rad(tlon[idx])      # (b, K)
            h = (torch.sin((la[:, :, None] - la[:, None, :]) / 2) ** 2 + torch.cos(la[:, :, None]) * torch.cos(la[:, None, :])
                 * torch.sin((lo[:, :, None] - lo[:, None, :]) / 2) ** 2)
            d = 2 * 6371.0 * torch.asin(torch.sqrt(h.clamp(0, 1)))           # (b, K, K) neighbour-to-neighbour km
            cost = (w[:, :, None] * d).sum(1).masked_fill(~valid, float("inf"))  # weighted distance to the others
            j = cost.argmin(1)
            out_lat.append(tlat[idx.gather(1, j[:, None])[:, 0]].cpu().numpy())
            out_lon.append(tlon[idx.gather(1, j[:, None])[:, 0]].cpu().numpy())
        return np.concatenate(out_lat), np.concatenate(out_lon)

    @torch.no_grad()
    def embed(d, y, split, tta=False):
        """Frozen-backbone embeddings for a split, cached on disk (reused across --k / head experiments).
        tta=True -> (n, 6, dim) embeddings of the 6 test-time views."""
        names = M.parts(a.backbone)
        mods = list(net["backbone"].parts) if len(names) > 1 else [net["backbone"]]
        return torch.cat([embed_one(nm, mod, d, y, split, tta) for nm, mod in zip(names, mods)], -1)

    @torch.no_grad()
    def embed_one(name, bb, d, y, split, tta):
        f = Path(a.cache_dir) / f"{name}_n{a.max_images}_s{a.seed}_{split}{'_tta' if tta else ''}.pt"
        if f.exists():
            feats = torch.load(f)
            if len(feats) == len(d): return feats
        set_mode(False); feats = []
        t = time.time()
        sz, mu, sd = M.backbone_info(name)
        tf = data.make_tta_transform(sz, mu, sd) if tta else data.make_transform(False, sz, mu, sd)
        for x, *_ in mk(d, y, False, tf, max(1, a.batch_size // 3) if tta else a.batch_size * 2):
            x = x.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                if tta:
                    b, v = x.shape[:2]; feats.append(bb(x.flatten(0, 1)).float().view(b, v, -1).cpu())
                else:
                    feats.append(bb(x).float().cpu())
        feats = torch.cat(feats); f.parent.mkdir(parents=True, exist_ok=True); torch.save(feats, f)
        print(f"embedded {name} {split}: {tuple(feats.shape)} in {time.time()-t:.0f}s -> {f}", flush=True)
        return feats

    def country_stage(train_emb, val_emb, test_feats):
        """Dedicated country classifier on frozen features, blended with the region model's country marginal.
        The blend weight is picked on the validation split."""
        C = len(countries); ctr, cva = cidx(tr), cidx(va)
        ch = nn.Sequential(nn.Linear(train_emb.shape[1], a.country_hidden), nn.ReLU(), nn.Dropout(0.3),
                           nn.Linear(a.country_hidden, C)).to(dev)
        dl = DataLoader(TensorDataset(train_emb, torch.as_tensor(ctr).long()), 512, shuffle=True)
        opt = torch.optim.AdamW(ch.parameters(), a.lr, weight_decay=0.01)
        total = a.country_epochs * len(dl)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: 0.5 * (1 + math.cos(math.pi * s_ / total)))
        def probs_of(model, feats):
            model.eval(); out = []
            with torch.no_grad():
                for i in range(0, len(feats), 2048):
                    f = feats[i:i + 2048].to(dev)
                    if f.dim() == 2: f = f[:, None]
                    b, v = f.shape[:2]
                    out.append(model(f.flatten(0, 1)).float().softmax(1).view(b, v, -1).mean(1).cpu().numpy())
            return np.concatenate(out)
        best_c = (-1, None)
        for ep in range(a.country_epochs):
            ch.train()
            for x, yc in dl:
                x, yc = x.to(dev), yc.to(dev)
                loss = F.cross_entropy(ch(x).float(), yc, label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            acc = float((probs_of(ch, val_emb).argmax(1) == cva).mean())
            print(f"[country] ep{ep} val acc {acc:.4f}", flush=True)
            if acc > best_c[0]: best_c = (acc, {k_: v.detach().clone() for k_, v in ch.state_dict().items()})
        ch.load_state_dict(best_c[1])
        if not a.no_checkpoints:
            torch.save({"state_dict": ch.state_dict(), "countries": list(countries)}, out / "country_head.pt")
        va_marg, te_marg = probs_of(net["head"], val_emb) @ rc_dist, last_probs["test"] @ rc_dist
        va_head, te_head = probs_of(ch, val_emb), probs_of(ch, test_feats)
        best_w = max(np.linspace(0, 1, 11), key=lambda w: ((w * va_head + (1 - w) * va_marg).argmax(1) == cva).mean())
        acc = lambda p: float((countries[p.argmax(1)] == te.country.values).mean())
        r = {"country_accuracy_head": acc(te_head), "country_accuracy_blend": acc(best_w * te_head + (1 - best_w) * te_marg),
             "country_blend_weight": float(best_w), "country_val_accuracy_head": best_c[0]}
        print("country:", r, flush=True)
        return r

    res, cms = {}, {}
    M.freeze_backbone(net)
    if a.cache_features:
        tds = lambda d, y, feats: TensorDataset(feats, torch.as_tensor(y).long(), torch.tensor(d.latitude.values), torch.tensor(d.longitude.values))
        train_emb = embed(tr.iloc[:n_main], ytr[:n_main], "train")
        if len(ex):
            train_emb = torch.cat([train_emb, embed(ex, ytr[n_main:], f"extra{len(ex)}_{Path(a.extra_image_root).name}")])
        val_emb = embed(va, yva, "val")
        ftr, fva = tds(tr, ytr, train_emb), tds(va, yva, val_emb)
        test_feats = embed(te, yte, "test", tta=a.tta)
        if test_feats.dim() == 2: test_feats = test_feats[:, None]
        bs = max(256, a.batch_size)
        h_tr, h_va = DataLoader(ftr, bs, shuffle=True), DataLoader(fva, bs)
        head_fn = lambda x: net["head"](x)
    else:
        h_tr, h_va, head_fn, test_feats = ltr, lva, lambda x: M.forward(net, x), None
    opt, sched = make_opt([{"params": net["head"].parameters(), "lr": a.lr}], a.head_epochs, len(h_tr))
    phase("extract", a.head_epochs, opt, sched, h_tr, h_va, head_fn)
    net.load_state_dict(best[1]); save = lambda name: a.no_checkpoints or torch.save(net.state_dict(), out / name)
    if a.ft_epochs > 0: save("model_extract.pt")   # with --ft-epochs 0 it would be a duplicate of model.pt
    res["extract"], cms["extract"] = test_eval(test_feats)          # test result for feature extraction alone
    if a.country_epochs > 0 and a.cache_features:
        res["extract"].update(country_stage(train_emb, val_emb, test_feats))
    if a.ft_epochs > 0:
        best = (-1e18, None)
        bb_params = M.unfreeze_top(net, a.unfreeze_from, a.clip_blocks)
        groups = [{"params": bb_params, "lr": a.ft_lr or a.lr / 100},   # reduced LR
                  {"params": net["head"].parameters(), "lr": a.lr / 10}]
        opt, sched = make_opt(groups, a.ft_epochs, len(ltr))
        phase("finetune", a.ft_epochs, opt, sched, ltr, lva, lambda x: M.forward(net, x))
        net.load_state_dict(best[1]); save("model_finetune.pt")
        res["finetune"], cms["finetune"] = test_eval()    # test result after fine-tuning
    final = "finetune" if a.ft_epochs > 0 else "extract"
    save("model.pt")   # net already holds the final phase's best weights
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

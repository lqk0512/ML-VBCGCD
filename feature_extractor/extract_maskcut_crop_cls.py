import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", required=True)
    ap.add_argument("--voc_trainval_root", required=True)
    ap.add_argument("--voc_test_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--maskcut_root", default="CutLER")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    src = Path(args.src_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mc_root = Path(args.maskcut_root).resolve()
    sys.path.insert(0, str(mc_root / "maskcut"))
    sys.path.insert(0, str(mc_root / "third_party"))
    import dino

    url = "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
    backbone = dino.ViTFeat(url, 768, "base", "k", 16).eval().to(device)
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    recs = [json.loads(l) for l in (src / "regions.jsonl").open() if l.strip()]
    roots = {"trainval": Path(args.voc_trainval_root), "test": Path(args.voc_test_root)}
    feats, batch, cache = [], [], (None, None)

    for i, r in enumerate(recs):
        assert int(r["feature_index"]) == i, f"Index mismatch at {i}"
        sp, iid = r["split"], str(r["image_id"]).split("/")[-1]
        key = (sp, iid)
        if cache[0] != key:
            img = Image.open(roots[sp] / "JPEGImages" / f"{iid}.jpg").convert("RGB")
            cache = (key, img)
        else:
            img = cache[1]
        ow, oh = img.size
        x1, y1, x2, y2 = r["bbox"]
        x1, y1 = max(0, min(ow - 1, int(np.floor(x1)))), max(0, min(oh - 1, int(np.floor(y1))))
        x2, y2 = max(x1 + 1, min(ow, int(np.ceil(x2)))), max(y1 + 1, min(oh, int(np.ceil(y2))))
        batch.append(tf(img.crop((x1, y1, x2, y2))))

        if len(batch) == args.batch_size or i == len(recs) - 1:
            with torch.no_grad():
                ten = torch.stack(batch).to(device)
                feats.append(backbone.model(ten).float().cpu().numpy())
            batch.clear()
        if (i + 1) % 4000 == 0 or i == len(recs) - 1:
            print(f"[maskcut_crop_cls] {i + 1}/{len(recs)} regions")

    X = np.concatenate(feats, axis=0).astype(np.float32)
    assert X.shape == (len(recs), 768) and np.isfinite(X).all()
    np.save(out / "features.npy", X)
    for fn in ("labels.npy", "regions.jsonl", "image_labels.json", "splits.json"):
        shutil.copy2(src / fn, out / fn)

    y = np.load(out / "labels.npy")
    splits = json.loads((out / "splits.json").read_text())
    leg = out / "dino-vitb16-sl"
    leg.mkdir(parents=True, exist_ok=True)
    for sp, pref in (("trainval", ""), ("test", "test_")):
        idx = np.asarray(splits[f"{sp}_indices"], dtype=np.int64)
        idx = idx[y[idx] >= 0]
        np.save(leg / f"{pref}features-dino-vitb16-sl.npy", X[idx])
        np.save(leg / f"{pref}labels-dino-vitb16-sl.npy", y[idx])
    print(f"Done maskcut_crop_cls: {X.shape} -> {out}")

if __name__ == "__main__":
    main()

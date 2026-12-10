import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from maskcut_voc2007 import VOC_CLASSES, read_xml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["global_cls", "gt_box"], required=True)
    ap.add_argument("--voc_trainval_root", required=True)
    ap.add_argument("--voc_test_root", required=True)
    ap.add_argument("--train_split", default="trainval")
    ap.add_argument("--eval_split", default="test")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--maskcut_root", default="CutLER")
    ap.add_argument("--fixed_size", type=int, default=0)
    ap.add_argument("--global_train_label", choices=["largest", "duplicate"], default="largest")
    ap.add_argument("--max_images", type=int, default=0)
    args = ap.parse_args()

    size = args.fixed_size or (224 if args.mode == "global_cls" else 480)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc_root = Path(args.maskcut_root).resolve()
    sys.path.insert(0, str(mc_root / "maskcut"))
    sys.path.insert(0, str(mc_root / "third_party"))
    import dino
    from TokenCut.unsupervised_saliency_detection import utils

    url = "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
    backbone = dino.ViTFeat(url, 768, "base", "k", 16).eval().to(device)
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    feats, labels, recs, img_labels = [], [], [], {}
    sp_idx = {"trainval": [], "test": []}
    gidx = 0

    for sp, root, src in (
        ("trainval", Path(args.voc_trainval_root), args.train_split),
        ("test", Path(args.voc_test_root), args.eval_split),
    ):
        ids = [l.strip().split()[0] for l in (root / "ImageSets/Main" / f"{src}.txt").open() if l.strip()]
        if args.max_images > 0:
            ids = ids[:args.max_images]
        for n, iid in enumerate(ids, 1):
            img = Image.open(root / "JPEGImages" / f"{iid}.jpg").convert("RGB")
            ow, oh = img.size
            boxes, gt_y = read_xml(root / "Annotations" / f"{iid}.xml")
            img_labels[iid] = sorted(set(int(x) for x in gt_y.tolist()))
            sq = img.resize((size, size), Image.Resampling.LANCZOS)
            I_res, _, _, fw, fh = utils.resize_pil(sq, 16)
            ten = to_tensor(I_res).unsqueeze(0).to(device)

            with torch.no_grad():
                if args.mode == "global_cls":
                    vec = backbone.model(ten)[0].float().cpu().numpy()
                    assert vec.shape == (768,), f"Unexpected CLS shape: {vec.shape}"
                    if sp == "test":
                        add_list = [(vec, int(gt_y[0]) if len(gt_y) else -1, [0.0, 0.0, float(ow), float(oh)])]
                    elif args.global_train_label == "duplicate":
                        add_list = [(vec, c, [0.0, 0.0, float(ow), float(oh)]) for c in img_labels[iid]]
                    else:
                        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                        best = int(np.argmax(areas)) if len(areas) else -1
                        add_list = [(vec, int(gt_y[best]), boxes[best].tolist())] if best >= 0 else []
                else:
                    pf = backbone(ten)[0]
                    if pf.ndim == 3: pf = pf[0]
                    grid = pf.reshape(768, fh, fw)
                    add_list = []
                    for b, y_i in zip(boxes, gt_y):
                        x1 = max(0, min(fw - 1, int(np.floor(b[0] / ow * fw))))
                        y1 = max(0, min(fh - 1, int(np.floor(b[1] / oh * fh))))
                        x2 = max(x1 + 1, min(fw, int(np.ceil(b[2] / ow * fw))))
                        y2 = max(y1 + 1, min(fh, int(np.ceil(b[3] / oh * fh))))
                        vec = grid[:, y1:y2, x1:x2].mean(dim=(1, 2)).float().cpu().numpy()
                        add_list.append((vec, int(y_i), [round(float(v), 3) for v in b]))

            for r_i, (vec, y_i, bb) in enumerate(add_list):
                if not np.isfinite(vec).all(): continue
                feats.append(vec); labels.append(y_i); sp_idx[sp].append(gidx)
                recs.append({"region_id": f"{iid}_r{r_i}", "image_id": iid, "split": sp, "bbox": bb, "feature_index": gidx, "label": y_i})
                gidx += 1
            if n % 500 == 0:
                print(f"[{args.mode}|{sp}] {n}/{len(ids)} imgs; rows={gidx}")

    X = np.asarray(feats, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    np.save(out_root / "features.npy", X)
    np.save(out_root / "labels.npy", y)
    with (out_root / "regions.jsonl").open("w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
    (out_root / "image_labels.json").write_text(json.dumps(img_labels, indent=2))
    (out_root / "splits.json").write_text(json.dumps({
        "class_names": VOC_CLASSES, "trainval_indices": sp_idx["trainval"],
        "test_indices": sp_idx["test"], "feature_dim": int(X.shape[1]), "num_regions": int(len(X)),
    }, indent=2))
    leg = out_root / "dino-vitb16-sl"
    leg.mkdir(parents=True, exist_ok=True)
    for sp, pref in (("trainval", ""), ("test", "test_")):
        idx = np.asarray(sp_idx[sp], dtype=np.int64)
        idx = idx[y[idx] >= 0]
        np.save(leg / f"{pref}features-dino-vitb16-sl.npy", X[idx])
        np.save(leg / f"{pref}labels-dino-vitb16-sl.npy", y[idx])
    print(f"Done {args.mode}: {X.shape} -> {out_root}")

if __name__ == "__main__":
    main()

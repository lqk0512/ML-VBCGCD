import glob, json, numpy as np
from collections import defaultdict
from pathlib import Path

METHODS = ["global_cls", "maskcut", "maskcut_crop_cls", "gt_box"]
M3_CFG = {
    "voc2007": (
        Path("outputs/voc2007_maskcut_dino_vitb16"),
        Path("data/voctrainval_06-nov-2007/VOCdevkit/VOC2007/ImageSets/Main/trainval.txt"),
        Path("data/voctest_06-nov-2007/VOCdevkit/VOC2007/ImageSets/Main/test.txt"),
    ),
    "voc2012": (
        Path("outputs/voc2012_maskcut_dino_vitb16"),
        Path("data/voctrainval_11-may-2012/VOCdevkit/VOC2012/ImageSets/Main/train.txt"),
        Path("data/voctrainval_11-may-2012/VOCdevkit/VOC2012/ImageSets/Main/val.txt"),
    ),
}

def to_arr(o):
    ks = sorted(o.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)) if isinstance(o, dict) else None
    return np.array([float(o[k]) for k in ks] if ks else [float(x) for x in o])

def parse_run(folder):
    files = sorted(glob.glob(f"{folder}/session_*_metrics.json"))
    H = np.full((len(files), 20), np.nan)
    prev, new_aps, all_aps, sess = 0, [], [], []
    for t, f in enumerate(files):
        d = json.load(open(f)); seen = d["num_seen_classes"]
        ap = to_arr(d["full_test"]["per_class_ap"]) * 100
        f1 = to_arr(d["full_test"]["per_class_f1"]) * 100
        H[t, :len(ap)] = ap; all_aps.append(ap.mean())
        o_ap = ap[:prev].mean() if t > 0 else np.nan
        n_ap = ap[prev:seen].mean() if t > 0 else np.nan
        o_f1 = f1[:prev].mean() if t > 0 else np.nan
        n_f1 = f1[prev:seen].mean() if t > 0 else np.nan
        if t > 0: new_aps.append(n_ap)
        sess.append((t, seen, ap.mean(), o_ap, n_ap, f1.mean(), o_f1, n_f1))
        prev = seen
    ft = json.load(open(files[-1]))["full_test"]
    mf = float(np.mean([np.nanmax(H[:5, c]) - H[5, c] for c in range(18)]))
    b_drop = float(H[0, :10].mean() - H[5, :10].mean())
    summary = [all_aps[-1], float(np.mean(all_aps)), ft["micro_f1"]*100, ft["macro_f1"]*100,
               ft["micro_precision"]*100, ft["micro_recall"]*100, float(np.mean(new_aps)), mf, b_drop]
    return summary, sess

lines = ["# Tổng hợp kết quả thực nghiệm ML-VBCGCD (B10-Inc2, threshold=0.200)\n"]

# --- Bảng 1: Tổng hợp Mục 1, 4, 5 & maskcut_crop_cls ---
lines.append("## 1. So sánh tổng hợp các phương pháp & Mean ± Std (Mục 1, 4, 5 + Ablation)\n")
for ds in ("voc2007", "voc2012"):
    lines.append(f"### {ds.upper()}\n")
    lines.append("| Phương pháp | Runs | Last AP | Avg AP | Micro-F1 | Macro-F1 | Micro-P | Micro-R | $M_d$ (New) | $M_f$ (Forget) | Base Drop |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in METHODS:
        dirs = sorted(p.parent for p in Path("logs").glob(f"{ds}_{m}_vbcgcd_inc2_*/voc_multilabel/session_05_metrics.json"))
        if not dirs: continue
        res = [parse_run(d)[0] for d in dirs]
        A = np.array(res)
        if len(res) > 1:
            mu, sd = A.mean(0), A.std(0, ddof=1)
            vals = [f"{a:.2f} ± {b:.2f}%" for a, b in zip(mu, sd)]
        else:
            vals = [f"{a:.2f}%" for a in A[0]]
        lines.append(f"| `{m}` | {len(res)} | " + " | ".join(vals) + " |")
    lines.append("")

# --- Bảng 2: Mục 2 - Tách Old/New theo từng session (seed 0) ---
lines.append("## 2. Diễn biến theo từng phiên Stage 0 → 5 — Tách Old/New (Mục 2, seed 0)\n")
for ds in ("voc2007", "voc2012"):
    for m in METHODS:
        dirs = sorted(p.parent for p in Path("logs").glob(f"{ds}_{m}_vbcgcd_inc2_*/voc_multilabel/session_05_metrics.json"))
        if not dirs: continue
        _, sess = parse_run(dirs[0])
        lines.append(f"### {ds.upper()} — `{m}` ({dirs[0].parent.name})\n")
        lines.append("| Stage | Seen | All AP | Old AP | New AP | All F1 | Old F1 | New F1 |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        fmt = lambda v: "-" if np.isnan(v) else f"{v:.2f}%"
        for st, seen, aap, oap, nap, af1, of1, nf1 in sess:
            lines.append(f"| {st} | {seen} | {fmt(aap)} | {fmt(oap)} | {fmt(nap)} | {fmt(af1)} | {fmt(of1)} | {fmt(nf1)} |")
        lines.append("")

# --- Bảng 3: Mục 3 - Thống kê dữ liệu & Proposal Oracle Recall ---
lines.append("## 3. Thống kê bộ dữ liệu & Nút cổ chai Proposal MaskCut (Mục 3)\n")
lines.append("| Dataset | Split | Images | Label Card | ≥2 Labels | Regions | Reg/Img | 0-Reg Imgs | Unmatched (-1) | Oracle Micro-R | Oracle Macro-R |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for ds, (root, tr_txt, te_txt) in M3_CFG.items():
    raw_lbl = json.loads((root / "image_labels.json").read_text())
    norm_lbl = {k.split("/")[-1]: set(v) for k, v in raw_lbl.items()}
    labels = np.load(root / "labels.npy")
    splits = json.loads((root / "splits.json").read_text())
    regs = [json.loads(l) for l in (root / "regions.jsonl").open()]
    for sp, txt in (("trainval", tr_txt), ("test", te_txt)):
        ids = [l.strip().split()[0] for l in txt.open() if l.strip()]
        sp_imgs = {i: norm_lbl[i] for i in ids if i in norm_lbl}
        cards = [len(v) for v in sp_imgs.values()]
        idx_list = splits[f"{sp}_indices"]
        rcnt, matched, unm = defaultdict(int), defaultdict(set), 0
        for idx in idx_list:
            iid = str(regs[idx].get("image_id", "")).split("/")[-1]
            rcnt[iid] += 1
            if labels[idx] >= 0: matched[iid].add(int(labels[idx]))
            else: unm += 1
        cnts = [rcnt.get(i, 0) for i in sp_imgs]
        gt_t = hit_t = 0; c_gt, c_hit = defaultdict(int), defaultdict(int)
        for iid, gts in sp_imgs.items():
            for c in gts:
                gt_t += 1; c_gt[c] += 1
                if c in matched.get(iid, ()): hit_t += 1; c_hit[c] += 1
        mic = 100.0 * hit_t / gt_t
        mac = 100.0 * np.mean([c_hit[c] / c_gt[c] for c in sorted(c_gt)])
        lines.append(f"| {ds.upper()} | {sp} | {len(sp_imgs)} | {np.mean(cards):.2f} | {100*np.mean([c>=2 for c in cards]):.1f}% | {len(idx_list)} | {np.mean(cnts):.2f} | {sum(c==0 for c in cnts)} | {100*unm/len(idx_list):.1f}% | {mic:.2f}% | {mac:.2f}% |")

out_md = Path("report_all_results.md")
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(out_md.read_text(encoding="utf-8"))
print(f"\n[Saved] -> {out_md.resolve()}")


#!/usr/bin/env bash

set -uo pipefail

LABELED_VALUES=(400 450 500 550 600 650)
NOVEL_VALUES=(50 75 100 125 150)
KNOWN_VALUES=(5 10 15 25)

SEED=0
GPU=1
LOG_DIR="logs/voc2007_grid_seed0"

mkdir -p "$LOG_DIR"

TOTAL=$(( ${#LABELED_VALUES[@]} * \
          ${#NOVEL_VALUES[@]} * \
          ${#KNOWN_VALUES[@]} ))
COUNT=0

SUMMARY="${LOG_DIR}/summary.csv"

# One CSV row per configuration
echo "run_name,num_labeled,num_novel_inc,num_known_inc,seed,exit_code,all_accuracy,old_accuracy,novel_accuracy,s0_accuracy,stage,seen_classes,test_images,test_regions,images_with_regions,images_without_regions,coverage,threshold,micro_f1,macro_f1,micro_precision,micro_recall,macro_ap,micro_f1_regions,macro_f1_regions,micro_precision_regions,micro_recall_regions,macro_ap_regions" > "$SUMMARY"

for LABELED in "${LABELED_VALUES[@]}"; do
  for NOVEL in "${NOVEL_VALUES[@]}"; do
    for KNOWN in "${KNOWN_VALUES[@]}"; do

      COUNT=$((COUNT + 1))

      RUN_NAME="voc2007_L${LABELED}_N${NOVEL}_K${KNOWN}_S${SEED}"
      LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

      echo
      echo "=================================================="
      echo "Run ${COUNT}/${TOTAL}: ${RUN_NAME}"
      echo "Started: $(date)"
      echo "=================================================="

      set +e
      CUDA_VISIBLE_DEVICES="$GPU" python -u main.py \
        --dataset voc2007 \
        --data_dir outputs/voc2007_maskcut_dino_vitb16 \
        --pretrained_model_name dino-vitb16-sl \
        --load_mode t5 \
        --base 10 \
        --increment 2 \
        --num_classes 20 \
        --num_dim 384 \
        --num_labeled "$LABELED" \
        --num_novel_inc "$NOVEL" \
        --num_known_inc "$KNOWN" \
        --n_epochs 1000 \
        --lr 4e-6 \
        --batch-size 128 \
        --seed "$SEED" \
        --multilabel_threshold 0.2 \
        --trail_name "$RUN_NAME" \
        2>&1 | tee "$LOG_FILE"

      EXIT_CODE=${PIPESTATUS[0]}

      # Extract only the final session's evaluation.
      python - "$LOG_FILE" "$SUMMARY" \
        "$RUN_NAME" "$LABELED" "$NOVEL" "$KNOWN" "$SEED" "$EXIT_CODE" <<'PY'
import csv
import re
import sys

(log_file, summary_file, run_name,
 labeled, novel, known, seed, exit_code) = sys.argv[1:]

with open(log_file, "r", errors="replace") as f:
    log = f.read()

def last_match(pattern, source):
    matches = list(re.finditer(pattern, source, re.MULTILINE | re.IGNORECASE))
    return matches[-1].group(1).strip() if matches else ""

# Find the final accuracy table containing All, Old, Novel and S0.
table_pattern = (
    r"\+\s*-{3,}.*?Accuracy.*?\+\s*\n"
    r".*?"
    r"\+\s*-{3,}\+.*?\n"
    r".*?"
    r"\+\s*-{3,}\+"
)
tables = list(re.finditer(table_pattern, log, re.DOTALL | re.IGNORECASE))

final_table = ""
for match in reversed(tables):
    candidate = match.group(0)
    if all(
        re.search(r"\|\s*" + name + r"\s*\|", candidate)
        for name in ("All", "Old", "Novel", "S0")
    ):
        final_table = candidate
        break

def accuracy(name):
    pattern = (
        r"\|\s*" + re.escape(name) +
        r"\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\|"
    )
    return last_match(pattern, final_table)

# Use only the last multi-label evaluation block.
blocks = list(re.finditer(
    r"========== VOC2007 MULTI-LABEL EVALUATION =========="
    r"(.*?)(?=\n========== VOC2007 MULTI-LABEL EVALUATION =========="
    r"|\Z)",
    log,
    re.DOTALL
))
final_block = blocks[-1].group(1) if blocks else ""

def field(pattern, source=final_block):
    return last_match(pattern, source)

def section_metrics(section_name):
    match = re.search(
        re.escape(section_name) + r"\s*(.*?)(?=\n\s*\[|\Z)",
        final_block,
        re.DOTALL
    )
    return match.group(1) if match else ""

full_test = section_metrics("[Full test]")
regions_only = section_metrics("[Images with regions only]")

def metric(name, source):
    return field(
        r"^\s*" + re.escape(name) +
        r"\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        source
    )

row = {
    "run_name": run_name,
    "num_labeled": labeled,
    "num_novel_inc": novel,
    "num_known_inc": known,
    "seed": seed,
    "exit_code": exit_code,

    "all_accuracy": accuracy("All"),
    "old_accuracy": accuracy("Old"),
    "novel_accuracy": accuracy("Novel"),
    "s0_accuracy": accuracy("S0"),

    "stage": field(r"^\s*Stage\s*:\s*(\d+)\s*$"),
    "seen_classes": field(r"^\s*Seen classes\s*:\s*(.+?)\s*$"),
    "test_images": field(r"^\s*Test images\s*:\s*(\d+)\s*$"),
    "test_regions": field(r"^\s*Test regions\s*:\s*(\d+)\s*$"),
    "images_with_regions": field(r"^\s*Images with regions\s*:\s*(\d+)\s*$"),
    "images_without_regions": field(r"^\s*Images without regions\s*:\s*(\d+)\s*$"),
    "coverage": field(r"^\s*Coverage\s*:\s*([0-9.]+)\s*$"),
    "threshold": field(r"^\s*Threshold\s*:\s*([0-9.]+)\s*$"),

    "micro_f1": metric("Micro-F1", full_test),
    "macro_f1": metric("Macro-F1", full_test),
    "micro_precision": metric("Micro-Precision", full_test),
    "micro_recall": metric("Micro-Recall", full_test),
    "macro_ap": metric("Macro-AP", full_test),

    "micro_f1_regions": metric("Micro-F1", regions_only),
    "macro_f1_regions": metric("Macro-F1", regions_only),
    "micro_precision_regions": metric("Micro-Precision", regions_only),
    "micro_recall_regions": metric("Micro-Recall", regions_only),
    "macro_ap_regions": metric("Macro-AP", regions_only),
}

with open(summary_file, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    writer.writerow(row)

print(
    f"[SUMMARY] {run_name}: "
    f"stage={row['stage']}, "
    f"All Accuracy={row['all_accuracy']}, "
    f"Micro-F1={row['micro_f1']}, "
    f"Macro-AP={row['macro_ap']}"
)
PY

      SUMMARY_EXIT=$?
      set -e

      if [ "$EXIT_CODE" -ne 0 ]; then
        echo "[ERROR] ${RUN_NAME} failed (exit=${EXIT_CODE})"
      elif [ "$SUMMARY_EXIT" -ne 0 ]; then
        echo "[ERROR] Failed to extract metrics for ${RUN_NAME}"
      else
        echo "[DONE] ${RUN_NAME}"
      fi

    done
  done
done

echo
echo "Grid search finished: $(date)"
echo "Summary: ${SUMMARY}"
echo "Logs: ${LOG_DIR}"

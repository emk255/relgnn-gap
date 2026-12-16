#!/bin/bash
# Download (internet needed) the RelBench DB + task for both relbench versions, the GloVe
# sentence-transformer and the released RelGNN checkpoint; with --warm, also build RelArena's
# RelGNN graph cache (shared by the dataset's tasks; rel-stack needs a lot of RAM, we used 256 GB).
#
#   bash jobs/prefetch.sh rel-f1 driver-dnf [--warm]
set -euo pipefail
cd "$(dirname "$0")/.."
source jobs/env.sh
DS=$1; TK=$2; WARM=${3:-}

# rb2 (2.1.2, shared with relarena): download DB + task tables, hash-verified.
# rb1 (1.1.0): DB downloads fine, but the server's task zips no longer match 1.1.0's
# pinned hashes, so compute the task tables from the DB with 1.1.0's own code.
for spec in "relarena:$ENV_RELARENA:1" "official_rb1:$ENV_OFFICIAL_RB1:0"; do
  IFS=: read -r name prefix dl_task <<< "$spec"
  XDG_CACHE_HOME=$(xdg_for_env "$name") "$prefix/bin/python" - "$DS" "$TK" "$dl_task" <<'EOF'
import sys, importlib.metadata
from relbench.datasets import get_dataset
from relbench.tasks import get_task
ds, tk, dl = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
get_dataset(ds, download=True).get_db()
task = get_task(ds, tk, download=dl)
for split in ("train", "val", "test"):
    t = task.get_table(split, mask_input_cols=False)
    print(split, len(t.df), "positives" if task.target_col in t.df else "",
          float(t.df[task.target_col].mean()) if task.target_col in t.df else "")
print("relbench", importlib.metadata.version("relbench"), "download_task" if dl else "computed", ds, tk)
EOF
done

"$ENV_RELARENA/bin/python" - "$DS" "$TK" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
SentenceTransformer("sentence-transformers/average_word_embeddings_glove.6B.300d")
ds, tk = sys.argv[1:3]
print(hf_hub_download(repo_id="tianlangchen/RelGNN", filename=f"{ds}_{tk}.pth"))
EOF
# The official script downloads into its --checkpoint_dir; prefetch there too.
"$ENV_OFFICIAL_RB1/bin/python" -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download(repo_id='tianlangchen/RelGNN', filename='${DS}_${TK}.pth', cache_dir='$SCR/relgnn_checkpoints'))"

if [ "$WARM" = --warm ]; then
  nice "$ENV_RELARENA/bin/python" -m relarena.models.relgnn.warm_cache \
    --dataset "$DS" --task "$TK" --cache-dir "$RELARENA_CACHE_DIR"
fi
echo "prefetch done $DS $TK"

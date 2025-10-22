NAME=verifier_O0_O2_3b_classifier

docker run -it  \
  --gpus=all \
  --ipc=host \
  --name $NAME \
  -v /home/shypula/decompile_search:/workspaces/decompile_search \
  -v /data0/shypula/decompile_search_workspace:/workspaces/decompile_search/data:cached \
  -e HF_HOME=/workspaces/decompile_search/data/hf_cache \
  -w /workspaces/decompile_search \
  huggingface/trl:0.23.0 \
  /bin/bash
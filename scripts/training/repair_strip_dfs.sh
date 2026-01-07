# /workspaces/decompile_search/data/exebench_mining/stripped_mining/real_simple_io_all.jsonl
# /workspaces/decompile_search/data/exebench_mining/stripped_mining/synth_rich_io_all.jsonl
# /workspaces/decompile_search/data/exebench_mining/stripped_mining/synth_simple_io_all.jsonl
python3 /workspaces/decompile_search/scripts/repair_results_df.py \
    --input_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/real_simple_io_all.jsonl \
    --output_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/_train_real_simple_io_results_successful_ed_repaired_all.jsonl \
    --successful_output_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/train_real_simple_io_results_successful_ed_repaired_successful.jsonl \
    --split train_real_simple_io

python3 /workspaces/decompile_search/scripts/repair_results_df.py \
    --input_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/synth_rich_io_all.jsonl \
    --output_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/_synth_rich_results_successful_ed_repaired_all.jsonl \
    --successful_output_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/synth_rich_results_successful_ed_repaired_successful.jsonl \
    --split train_synth_rich_io

python3 /workspaces/decompile_search/scripts/repair_results_df.py \
    --input_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/synth_simple_io_all.jsonl \
    --output_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/_synth_simple_io_results_successful_ed_repaired_all.jsonl \
    --successful_output_path /workspaces/decompile_search/data/exebench_mining/stripped_mining/synth_simple_io_results_successful_ed_repaired_successful.jsonl \
    --split train_synth_simple_io

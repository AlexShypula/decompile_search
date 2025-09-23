import pytest
import os
import json
import numpy as np
from typing import List, Dict, Any
from src.models.vllm_sampler import VLLMSampler, VLLMSamplerClientServer
from scripts.search import format_edit_prompt, SearchConfig
from scripts.create_training_pairs import extract_input_data
import pandas as pd
import logging

logger = logging.getLogger(__name__)



# Checkpoint model path - requires specific prompt formatting
CHECKPOINT_MODEL = "/workspaces/decompile_search/data/models/train_real_simple_io/edit_with_ghidra_O0_llama3B/checkpoint-16000"
DATA_PATH = "/workspaces/decompile_search/data/exebench_mining/valid_real/reeval_results_caching_no_strip/inference_22b_n1_ghidra_O0/evaluated_results/detailed_results.jsonl"
GHIDRA_INPUT_COLUMN = "decompile_-O0.source"

PROMPT_FORMAT = "edit_with_ghidra"

# Test only a couple of rows since this uses the full checkpoint model
TEST_DATA_INDICES = [0, 1]
VISIBLE_DEVICES = [6,7]

GPU_MEMORY_UTILIZATION = 0.9

cfg = SearchConfig(
    input_file=DATA_PATH,
    output_dir="test_vllm_sampler_dataset",
    edit_model_path=CHECKPOINT_MODEL,
    tensor_parallel_size=1,
    max_model_len=1024,
    gpu_memory_utilization=GPU_MEMORY_UTILIZATION,   
    trust_remote_code=True,
    decompilation_input_column=GHIDRA_INPUT_COLUMN,
    ghidra_input_column=GHIDRA_INPUT_COLUMN,
    edit_input_column="generations",
    reference_asm_column="disassembly_-O0",
    data_type="real",
    opt_level="-O0",
    compiler_flags="-fno-inline -fkeep-static-functions -fno-builtin -lm -pipe",
    search_depth=4,
    search_breadth=8,
    search_beam_width=2,
    parallel_exebench_workers=10,
    parallel_row_processing_workers=3,
    decompile=False,
    early_stop_strategy="io_correct",
    skip_execution=False,
    results_column_name="results",
    decompile_model_name=None,
    edit_prompt_format=PROMPT_FORMAT,
)


class TestVLLMSamplerDataset:
    """Test VLLMSampler with a dataset."""

    
    @pytest.fixture(scope="session")
    def original_sampler(self):
        """Create original VLLMSampler with basic model."""
        os.environ["CUDA_VISIBLE_DEVICES"] = str(VISIBLE_DEVICES[0])
        sampler = VLLMSampler(
            model_name=CHECKPOINT_MODEL,
            tensor_parallel_size=1,
            max_model_len=1024,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            trust_remote_code=True,
            n=2,
            temperature=1e-10,
            top_p=0.9,
            max_tokens=256,
            stop_sequences=['\n\n']
        )
        yield sampler
        try:
            sampler.cleanup()
        except Exception as e:
            print(f"Cleanup warning: {e}")

    @pytest.fixture(scope="session")
    def client_server_sampler(self):
        """Create VLLMSamplerClientServer with basic model."""
        os.environ["CUDA_VISIBLE_DEVICES"] = str(VISIBLE_DEVICES[1])
        sampler = VLLMSamplerClientServer(
            model_name=CHECKPOINT_MODEL,
            tensor_parallel_size=1,
            max_model_len=1024,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            trust_remote_code=True,
            n=2,
            temperature=1e-10,
            top_p=0.9,
            max_tokens=256,
            stop_sequences=['\n\n'],
            port=8001,
            startup_timeout=240,  # Reduced timeout for basic model
            visible_devices=VISIBLE_DEVICES[1],
        )
        yield sampler
        try:
            sampler.cleanup()
        except Exception as e:
            print(f"Cleanup warning: {e}")
            
            
    @pytest.fixture(scope="session")
    def dataset(self):
        """Load the dataset."""
        data = [] 
        with open(DATA_PATH, "r") as f:
            for line in f:
                data.append(json.loads(line))
        dataset = pd.DataFrame(data)
        return dataset
    
    @pytest.mark.parametrize("index", TEST_DATA_INDICES)
    def test_prompt_format(self, dataset, index):
        """Test that the original sampler and the client-server sampler produce the same results."""
        ghidra_input = extract_input_data(dataset.iloc[index], GHIDRA_INPUT_COLUMN)
        generations = dataset.iloc[index]["generations"]
        llm_decompiled_input = generations[0]
        result = dataset.iloc[index]["results"]["0"]
        prompt = format_edit_prompt(llm_decompiled_input, ghidra_input, result, PROMPT_FORMAT, cfg)
        
        logger.info(f"{'-'*35} Test Prompt Format for index {index} {'-'*35}")
        logger.info(f"Ghidra input for index {index}: {ghidra_input}")
        logger.info(f"LLM decompiled input for index {index}: {llm_decompiled_input}")
        logger.info(f"Result for index {index}: {result}")
        logger.info(f"Prompt for index {index}: {prompt}")
        logger.info(f"{'-'*35} Test Prompt Format for index {index} {'-'*35}")
        
    @pytest.mark.parametrize("index", TEST_DATA_INDICES)
    def test_sampler_output(self, dataset, original_sampler, client_server_sampler, index):
        """Test that the original sampler and the client-server sampler produce the same results."""
        ghidra_input = extract_input_data(dataset.iloc[index], GHIDRA_INPUT_COLUMN)
        generations = dataset.iloc[index]["generations"]
        results = dataset.iloc[index]["results"]
        llm_decompiled_input = generations[0]
        result = results["0"]
        prompt = format_edit_prompt(llm_decompiled_input, ghidra_input, result, PROMPT_FORMAT, cfg)
        logger.info(f"{'-'*35} Test Sampler Output for index {index} {'-'*35}")
        logger.info(f"Ghidra input for index {index}: {ghidra_input}")
        logger.info(f"LLM decompiled input for index {index}: {llm_decompiled_input}")
        logger.info(f"Result for index {index}: {result}")
        logger.info(f"Prompt for index {index}: {prompt}")
        original_result = original_sampler.sample(prompt, max_tokens=256, n=1, temperature=0.0)
        client_server_result = client_server_sampler.sample(prompt, max_tokens=256, n=1, temperature=0.0)
        original_text = original_result[0].outputs[0].text
        client_server_text = client_server_result[0].outputs[0].text
        
        assert original_text == client_server_text
        logger.info(f"{'-'*35} Test Sampler Output for index {index} {'-'*35}")
        logger.info(f"Original result for index {index}: {original_result}")
        logger.info(f"Client-server result for index {index}: {client_server_result}")
        logger.info(f"{'-'*35} Test Sampler Output for index {index} {'-'*35}")
    
    
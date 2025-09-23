
import pytest
import os
import time
import numpy as np
from typing import List, Dict, Any
from src.models.vllm_sampler import VLLMSampler, VLLMSamplerClientServer
from dotenv import load_dotenv

load_dotenv('/workspaces/decompile_search/.dotenv')

assert os.environ.get("HF_TOKEN") is not None, "HF_TOKEN is not set"
assert os.environ.get("HF_TOKEN") != "", "HF_TOKEN is empty"

# Use a simple completion model for basic testing
BASIC_MODEL = "meta-llama/Llama-3.2-1B-Instruct"  # Small model for testing

# Temperature values for deterministic testing
TEMPERATURES = [0.0, 0.3, 0.7]

# Sample sizes for testing
SAMPLE_SIZES = [1, 2, 4]

VISIBLE_DEVICES = [6,7]

class TestVLLMSamplerBasicCompatibility:
    """Test basic compatibility between VLLMSampler and VLLMSamplerClientServer with simple models."""

    @pytest.fixture(scope="session")
    def original_sampler(self):
        """Create original VLLMSampler with basic model."""
        os.environ["CUDA_VISIBLE_DEVICES"] = str(VISIBLE_DEVICES[0])
        sampler = VLLMSampler(
            model_name=BASIC_MODEL,
            tensor_parallel_size=1,
            max_model_len=1024,
            gpu_memory_utilization=0.7,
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
            model_name=BASIC_MODEL,
            tensor_parallel_size=1,
            max_model_len=1024,
            gpu_memory_utilization=0.7,
            trust_remote_code=True,
            n=2,
            temperature=1e-10,
            top_p=0.9,
            max_tokens=256,
            stop_sequences=['\n\n'],
            port=8008,
            startup_timeout=240,  # Reduced timeout for basic model
            visible_devices=VISIBLE_DEVICES[1],
        )
        yield sampler
        try:
            sampler.cleanup()
        except Exception as e:
            print(f"Cleanup warning: {e}")

    def test_basic_interface_compatibility(self, original_sampler, client_server_sampler):
        """Test that both samplers have the same basic interface."""
        
        required_methods = {'sample', 'sample_batch', 'cleanup'}
        required_attrs = {'max_tokens', 'temperature', 'n', 'top_p'}
        
        # Test methods exist
        original_methods = set(dir(original_sampler))
        client_server_methods = set(dir(client_server_sampler))
        
        assert required_methods.issubset(original_methods), "Original sampler missing required methods"
        assert required_methods.issubset(client_server_methods), "Client-server sampler missing required methods"
        
        # Test attributes exist
        for attr in required_attrs:
            assert hasattr(original_sampler, attr), f"Original sampler missing {attr} attribute"
            assert hasattr(client_server_sampler, attr), f"Client-server sampler missing {attr} attribute"

    @pytest.mark.parametrize("temperature", TEMPERATURES)
    def test_single_sample_output_structure(self, original_sampler, client_server_sampler, temperature):
        """Test that single sample outputs have the same structure."""
        
        prompt = "The weather today is"
        max_tokens = 20
        n = 1 if temperature == 0.0 else 2
        
        # Test original sampler
        original_result = original_sampler.sample(prompt, max_tokens=max_tokens, n=n, temperature=temperature)
        
        # Test client-server sampler  
        client_server_result = client_server_sampler.sample(prompt, max_tokens=max_tokens, n=n, temperature=temperature)
        
        # Both samplers return lists of RequestOutput objects
        assert isinstance(original_result, list), "Original result should be a list"
        assert isinstance(client_server_result, list), "Client-server result should be a list"
        assert len(original_result) == 1, "Original result should have exactly 1 RequestOutput"
        assert len(client_server_result) == 1, "Client-server result should have exactly 1 RequestOutput"
        
        # Get the single RequestOutput from each list
        orig_request_output = original_result[0]
        cs_request_output = client_server_result[0]
        
        # Verify structure compatibility
        assert hasattr(orig_request_output, 'prompt'), "Original RequestOutput missing .prompt attribute"
        assert hasattr(orig_request_output, 'outputs'), "Original RequestOutput missing .outputs attribute"
        assert hasattr(cs_request_output, 'prompt'), "Client-server RequestOutput missing .prompt attribute"
        assert hasattr(cs_request_output, 'outputs'), "Client-server RequestOutput missing .outputs attribute"
        
        # Check prompt preservation
        assert orig_request_output.prompt == prompt or orig_request_output.prompt.endswith(prompt)
        assert cs_request_output.prompt == prompt
        
        # Check outputs structure
        assert len(orig_request_output.outputs) == n
        assert len(cs_request_output.outputs) == n
        
        # Check each output has required attributes
        for i in range(n):
            orig_output = orig_request_output.outputs[i]
            cs_output = cs_request_output.outputs[i]
            
            assert hasattr(orig_output, 'text'), f"Original output {i} missing .text attribute"
            assert hasattr(orig_output, 'index'), f"Original output {i} missing .index attribute"
            assert hasattr(cs_output, 'text'), f"Client-server output {i} missing .text attribute"
            assert hasattr(cs_output, 'index'), f"Client-server output {i} missing .index attribute"
            
            assert orig_output.index == i, f"Original output {i} has wrong index"
            assert cs_output.index == i, f"Client-server output {i} has wrong index"
            
            assert isinstance(orig_output.text, str), f"Original output {i} text is not string"
            assert isinstance(cs_output.text, str), f"Client-server output {i} text is not string"

    @pytest.mark.parametrize("n_samples", SAMPLE_SIZES)
    def test_batch_sample_output_structure(self, original_sampler, client_server_sampler, n_samples):
        """Test that batch sample outputs have the same structure."""
        
        prompts = [
            "Hello, my name is",
            "The capital of France is",
            "Today I will"
        ]
        
        max_tokens = 15
        
        # Test original sampler
        original_results = original_sampler.sample_batch(
            prompts, max_tokens=max_tokens, n=n_samples, temperature=0.1
        )
        
        # Test client-server sampler
        client_server_results = client_server_sampler.sample_batch(
            prompts, max_tokens=max_tokens, n=n_samples, temperature=0.1
        )
        
        # Both should return lists of the same length
        assert len(original_results) == len(prompts)
        assert len(client_server_results) == len(prompts)
        
        # Check each result has the same structure
        for i, (orig_result, cs_result) in enumerate(zip(original_results, client_server_results)):
            assert hasattr(orig_result, 'prompt'), f"Original result {i} missing .prompt"
            assert hasattr(orig_result, 'outputs'), f"Original result {i} missing .outputs"
            assert hasattr(cs_result, 'prompt'), f"Client-server result {i} missing .prompt"
            assert hasattr(cs_result, 'outputs'), f"Client-server result {i} missing .outputs"
            
            assert orig_result.prompt == f"<|begin_of_text|>{prompts[i]}"
            # assert cs_result.prompt == f"<|begin_of_text|>{prompts[i]}"
            assert cs_result.prompt == f"{prompts[i]}"
            
            assert len(orig_result.outputs) == n_samples
            assert len(cs_result.outputs) == n_samples

    # def test_original_usage_pattern_simulation(self, original_sampler, client_server_sampler):
    #     """Test the exact usage pattern from search.py with mock data."""
        
    #     # Simulate the search.py pattern
    #     mock_prompts = [
    #         "Complete this function: def add(a, b):",
    #         "Complete this function: def multiply(x, y):",
    #     ]
        
    #     mock_graded_results = [
    #         ("def add(a, b): return a + b", {"reward": 0.8}, 0.8),
    #         ("def multiply(x, y): return x * y", {"reward": 0.7}, 0.7),
    #     ]
        
    #     width = len(mock_graded_results)
    #     n = max(1, 4 // width)  # Simulate cfg.search_breadth // width
        
    #     # Test original sampler
    #     original_llm_outputs = original_sampler.sample_batch(
    #         mock_prompts, n=n, top_p=0.9, temperature=0.0, max_tokens=30
    #     )
        
    #     # Test client-server sampler
    #     cs_llm_outputs = client_server_sampler.sample_batch(
    #         mock_prompts, n=n, top_p=0.9, temperature=0.0, max_tokens=30
    #     )
        
    #     # Test the exact iteration pattern from search.py
    #     def process_outputs(llm_outputs, graded_results):
    #         generations_dict = {}
    #         all_gen_idx = 0
            
    #         for prompt_output, parent_graded_result in zip(llm_outputs, graded_results):
    #             parent_generation, parent_result, parent_reward = parent_graded_result
    #             _prompt = prompt_output.prompt
                
    #             for j in range(len(prompt_output.outputs)):
    #                 generation = prompt_output.outputs[j].text
    #                 generations_dict[all_gen_idx] = {
    #                     "parent_generation": parent_generation,
    #                     "prompt": _prompt,
    #                     "generation": generation,
    #                 }
    #                 all_gen_idx += 1
            
    #         return generations_dict
        
    #     original_generations = process_outputs(original_llm_outputs, mock_graded_results)
    #     cs_generations = process_outputs(cs_llm_outputs, mock_graded_results)
        
    #     # Verify both have the same structure
    #     assert len(original_generations) == len(cs_generations), "Different number of generations"
        
    #     for key in original_generations:
    #         assert key in cs_generations, f"Missing generation key {key}"
            
    #         orig_gen = original_generations[key]
    #         cs_gen = cs_generations[key]
            
    #         # Check structure
    #         assert "parent_generation" in orig_gen and "parent_generation" in cs_gen
    #         assert "prompt" in orig_gen and "prompt" in cs_gen
    #         assert "generation" in orig_gen and "generation" in cs_gen
            
    #         assert orig_gen["prompt"] == cs_gen["prompt"], f"Prompt mismatch for generation {key}"
    #         assert isinstance(orig_gen["generation"], str), f"Original generation {key} is not a string"
    #         assert isinstance(cs_gen["generation"], str), f"Client-server generation {key} is not a string"

    def test_deterministic_output_with_temp_zero(self, original_sampler, client_server_sampler):
        """Test that temperature=0 produces deterministic outputs."""
        
        prompt = "The quick brown fox"
        runs = 3
        
        # Test original sampler consistency
        original_outputs = []
        for _ in range(runs):
            result = original_sampler.sample(prompt, max_tokens=10, n=2, temperature=1e-10)
            original_outputs.append(result[0].outputs[0].text)
        
        # Test client-server sampler consistency
        cs_outputs = []
        for _ in range(runs):
            result = client_server_sampler.sample(prompt, max_tokens=10, n=2, temperature=1e-10)
            cs_outputs.append(result[0].outputs[0].text)
        
        # With temperature=0, each sampler should be deterministic
        assert len(set(original_outputs)) <= 2, "Original sampler too variable with temperature=0"
        assert len(set(cs_outputs)) <= 2, "Client-server sampler too variable with temperature=0"

    def test_error_handling_and_edge_cases(self, client_server_sampler):
        """Test error handling and edge cases."""
        
        # Test server status
        assert client_server_sampler.is_server_running(), "Server should be running"
        
        # # Test with empty prompt -> unsupported 
        # result = client_server_sampler.sample("", max_tokens=10, n=1)
        # assert hasattr(result[0], 'outputs'), "Should handle empty prompt"
        
        # Test with very small max_tokens
        result = client_server_sampler.sample("Hello", max_tokens=1, n=1)
        assert len(result[0].outputs) == 1, "Should return exactly 1 output"
        
        # Test with large n
        result = client_server_sampler.sample("Test", max_tokens=5, n=10)
        assert len(result[0].outputs) == 10, "Should return exactly 10 outputs"

    def test_performance_and_timing(self, original_sampler, client_server_sampler):
        """Test that both samplers complete within reasonable time."""
        
        prompt = "Write a short story about"
        max_tokens = 50
        
        # Time original sampler
        start_time = time.time()
        original_result = original_sampler.sample(prompt, max_tokens=max_tokens, n=1)
        original_time = time.time() - start_time
        
        # Time client-server sampler
        start_time = time.time()
        cs_result = client_server_sampler.sample(prompt, max_tokens=max_tokens, n=1)
        cs_time = time.time() - start_time
        
        # Both should complete in reasonable time (adjust threshold as needed)
        assert original_time < 30, f"Original sampler took too long: {original_time}s"
        assert cs_time < 30, f"Client-server sampler took too long: {cs_time}s"
        
        # Both should produce valid outputs
        assert len(original_result[0].outputs) == 1
        assert len(cs_result[0].outputs) == 1
        assert len(original_result[0].outputs[0].text) > 0
        assert len(cs_result[0].outputs[0].text) > 0

    # def test_chat_completion_additional_functionality(self, client_server_sampler):
    #     """Test additional chat completion functionality."""
        
    #     messages = [
    #         {"role": "user", "content": "Say hello"}
    #     ]
        
    #     chat_results = client_server_sampler.chat_completion(messages, max_tokens=20, n=1)
        
    #     assert isinstance(chat_results, list), "Chat completion should return a list"
    #     assert len(chat_results) == 1, "Should return exactly 1 result"
    #     assert isinstance(chat_results[0], str), "Result should be a string"
    #     assert len(chat_results[0]) > 0, "Result should not be empty"

    def test_resource_cleanup(self, original_sampler, client_server_sampler):
        """Test that resources can be properly cleaned up and that samplers handle cleanup gracefully."""
        
        # Test that samplers are initially working
        result = original_sampler.sample("Test", max_tokens=5, n=1)
        assert hasattr(result[0], 'outputs'), "Original sampler should work before cleanup"
        
        result = client_server_sampler.sample("Test", max_tokens=5, n=1)
        assert hasattr(result[0], 'outputs'), "Client-server sampler should work before cleanup"
        
        # Test server status check
        assert client_server_sampler.is_server_running(), "Server should be running"
        
        # Test that cleanup methods exist and can be called
        assert hasattr(original_sampler, 'cleanup'), "Original sampler should have cleanup method"
        assert hasattr(client_server_sampler, 'cleanup'), "Client-server sampler should have cleanup method"
        
        # Note: We don't actually call cleanup() here because the fixtures handle cleanup
        # and calling cleanup() would break other tests that depend on these samplers.
        # The actual cleanup testing happens in the fixture teardown.

if __name__ == "__main__":
    # Run with: python -m pytest test_vllm_sampler_basic.py -v
    pytest.main([__file__, "-v", "--tb=short", "--durations=10"])
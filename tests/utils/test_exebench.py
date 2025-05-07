import pytest
import os
import tempfile
import json
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator, diff_io, exebench_dict_to_dict

class TestExebenchEvaluator:
    @pytest.fixture
    def exebench_row(self):
        """Load a sample row from ExeBench dataset."""
        dataset = load_dataset('jordiae/exebench', split='test_synth', trust_remote_code=True)
        return dataset[0]
    
    def test_compile_and_run_first_test_case(self, exebench_row):
        """Test compiling and running the first test case."""
        # Initialize the evaluator
        evaluator = ExebenchEvaluator(exebench_row)
        
        # Get the reference output for the first test case
        ref_outputs = evaluator.get_reference_outputs(data_type='synthetic', test_case_idx=0)
        
        # Expected output for the first test case
        expected_output = {
            'SCC': {
                'InterruptVector': 0,
                'MIE': 0,
                'PointerBits': 0,
                'SCC_Interrupt_Type': 0
            },
            'Wire_SCCInterruptRequest': 989,
            'Wire_VIA1_iA7_SCCwaitrq': 394,
            'Wires': [70, 96, 106, 83, 116, 5, 97, 38, 103, 39, 41, 39, 111, 54, 25, 36, 
                     71, 121, 81, 115, 62, 105, 47, 53, 36, 68, 112, 67, 36, 56, 107, 15]
        }
        
        # Check if the output matches the expected output
        assert 'synthetic' in ref_outputs, "Synthetic data should be available"
        actual_output = ref_outputs['synthetic'][0]  # First (only) output for this test case
        
        # Print outputs for debugging
        print("Actual output:", json.dumps(actual_output, indent=2))
        print("Expected output:", json.dumps(expected_output, indent=2))
        
        # Compare outputs
        assert diff_io(actual_output, expected_output), "Output should match expected output"
    
    def test_decompiled_output_matches_reference(self, exebench_row):
        """Test that decompiled output matches reference output."""
        # Initialize the evaluator
        evaluator = ExebenchEvaluator(exebench_row)
        
        # Get the original function definition
        func_def = exebench_row.get('func_def')
        
        # Get reference output for the first test case
        ref_outputs = evaluator.get_reference_outputs(data_type='synthetic', test_case_idx=0)
        
        # Get decompiled output using the original function (should match reference)
        dec_outputs = evaluator.get_decompiled_outputs(
            func_def, data_type='synthetic', test_case_idx=0
        )
        
        # Check if outputs match
        assert 'synthetic' in ref_outputs, "Synthetic data should be available"
        assert 'synthetic' in dec_outputs, "Synthetic data should be available"
        
        ref_output = ref_outputs['synthetic'][0]
        dec_output = dec_outputs['synthetic'][0]
        
        # Print outputs for debugging
        print("Reference output:", json.dumps(ref_output, indent=2))
        print("Decompiled output:", json.dumps(dec_output, indent=2))
        
        # Compare outputs
        assert diff_io(ref_output, dec_output), "Decompiled output should match reference output"
    
    
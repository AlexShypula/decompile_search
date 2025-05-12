import pytest
import pprint
import json
import re
from datasets import load_dataset
from src.utils.exebench import ExebenchEvaluator, diff_io, exebench_dict_to_dict

SKIP_SYNTH_TESTS = False
SKIP_REAL_TESTS = False

class TestExebenchEvaluator:
    @pytest.fixture
    def exebench_row(self):
        """Load a sample row from ExeBench dataset."""
        dataset = load_dataset('jordiae/exebench', split='test_synth', trust_remote_code=True)
        return dataset[0]
    
    @pytest.fixture
    def exebench_real_row(self):
        """Load the first sample row from ExeBench 'test_real' split."""
        dataset = load_dataset('jordiae/exebench', split='test_real', trust_remote_code=True)
        # Directly return the first row. The test will validate if it's usable.
        if len(dataset) == 0:
            pytest.skip("'test_real' split is empty.")
            return None
        return dataset[0]
    
    @pytest.mark.skipif(SKIP_SYNTH_TESTS, reason="Skipping synthetic tests")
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
    
    @pytest.mark.skipif(SKIP_SYNTH_TESTS, reason="Skipping synthetic tests")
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
    
    @pytest.mark.skipif(SKIP_REAL_TESTS, reason="Skipping real tests")
    def test_compile_and_run_first_real_test_case(self, exebench_real_row):
        """Test compiling and running the first 'real' test case and print its output."""
        if exebench_real_row is None:
            pytest.skip("Skipping test as no suitable 'real' data row was found.")

        evaluator = ExebenchEvaluator(exebench_real_row)

        # Check if 'real' data is actually available for this row (fixture should ensure this)
        available_types = evaluator.get_available_data_types()
        assert 'real' in available_types, "The fixture should provide a row with 'real' data."
        
        # Ensure there are I/O pairs for 'real' data
        assert evaluator.real['io_pairs'] is not None, "Real I/O pairs should exist."
        assert evaluator.real['io_pairs']['input'], "Real inputs should not be empty."
        assert len(evaluator.real['io_pairs']['input']) > 0, "Real inputs should have at least one test case."

        print(f"Attempting to get reference output for 'real' data, test_case_idx=0")
        print(f"Row details: func_name={evaluator.func_name}, real_deps available: {bool(evaluator.real['deps'])}")
        print(f"Number of real test cases: {len(evaluator.real['io_pairs']['input'])}")


        # Get the reference output for the first 'real' test case
        ref_outputs = evaluator.get_reference_outputs(data_type='real', test_case_idx=0)

        assert 'real' in ref_outputs, "Outputs for 'real' data should be available."
        assert ref_outputs['real'], "The 'real' output list should not be empty."
        
        real_output = ref_outputs['real'][0] # First (only) output for this test case
        
        expected_output = {"c": "42clefy"}
        
        assert diff_io(real_output, expected_output), f"Output should match expected output: {expected_output} != {real_output}"
        
        print("\n--- Real Output (Test Case 0) ---")
        print(json.dumps(real_output, indent=2))
        print("--- End Real Output ---\n")
        
        # Basic assertion that we got some output
        assert real_output is not None, "The 'real' output should not be None."
    
    @pytest.mark.skipif(SKIP_REAL_TESTS, reason="Skipping real tests")
    def test_get_reference_outputs_real(self, exebench_real_row):
        """Test get_reference_outputs for 'real' data and print its output."""
        if exebench_real_row is None:
            pytest.skip("Skipping test as no suitable 'real' data row was found by the fixture.")

        evaluator = ExebenchEvaluator(exebench_real_row)

        available_types = evaluator.get_available_data_types()
        if 'real' not in available_types:
            pytest.skip(f"Skipping test as 'real' data is not available for row with func_name={evaluator.func_name}.")
        
        if not evaluator.real.get('io_pairs') or not evaluator.real['io_pairs'].get('input') or not evaluator.real['io_pairs']['input']:
            pytest.skip(f"Skipping test as 'real' data for row with func_name={evaluator.func_name} has no input test cases.")

        print(f"Testing get_reference_outputs for 'real' data, func_name={evaluator.func_name}")

        ref_outputs = evaluator.get_reference_outputs(data_type='real', test_case_idx=None)

        assert 'real' in ref_outputs, "Outputs for 'real' data should be available."
        assert ref_outputs['real'], "The 'real' output list should not be empty."
        
        real_output_data = ref_outputs['real'][0]
        
        print("\n--- Reference Output (Real Data, Test Case 0) ---")
        print(json.dumps(real_output_data, indent=2))
        print("--- End Reference Output ---\n")
        
        print(f"Ref outputs real: {ref_outputs['real']}")
        
        expected_real_output_list = [{'c': '42clefy'}, {'c': '62jghmlev'}, {'c': '28hhhubowiivwgrlspjtqbxyofo'}, {'c': '64wqogifmmpksq'}, {'c': '35xnmgdmqhxskqlxpivekhwopkxh'}, {'c': '09cnklnd'}, {'c': '97q'}, {'c': ';0pbgqkqvomqwxiibvdvxs'}, {'c': '58uwrbwrqeysmnudlp'}, {'c': '62vefxrqbrosuryskbqxxhqxxtdz'}]
        
        for i in range(len(expected_real_output_list)):
            assert diff_io(expected_real_output_list[i], ref_outputs['real'][i]), \
                f"Decompiled 'real' output should match reference 'real' output. Ref: {expected_real_output_list[i]}, Dec: {ref_outputs['real'][i]}"
        
        assert real_output_data is not None, "The 'real' output data should not be None."

    @pytest.mark.skipif(SKIP_REAL_TESTS, reason="Skipping real tests")
    def test_decompiled_matches_reference_real(self, exebench_real_row):
        """Test that decompiled output matches reference output for 'real' data."""
        if exebench_real_row is None:
            pytest.skip("Skipping test as no suitable 'real' data row was found by the fixture.")

        evaluator = ExebenchEvaluator(exebench_real_row)

        available_types = evaluator.get_available_data_types()
        if 'real' not in available_types:
            pytest.skip(f"Skipping test as 'real' data is not available for row with func_name={evaluator.func_name}.")

        if not evaluator.real.get('io_pairs') or not evaluator.real['io_pairs'].get('input') or not evaluator.real['io_pairs']['input']:
            pytest.skip(f"Skipping test as 'real' data for row with func_name={evaluator.func_name} has no input test cases.")

        func_def = exebench_real_row.get('func_def')
        if not func_def:
            pytest.skip(f"Skipping test as 'func_def' is not available for row with func_name={evaluator.func_name}.")

        print(f"Testing decompiled matches reference for 'real' data, func_name={evaluator.func_name}")

        ref_outputs = evaluator.get_reference_outputs(data_type='real', test_case_idx=None)
        dec_outputs = evaluator.get_decompiled_outputs(func_def, data_type='real', test_case_idx=None)

        assert 'real' in ref_outputs, "Reference outputs for 'real' data should be available."
        assert ref_outputs['real'], "The 'real' reference output list should not be empty."
        assert 'real' in dec_outputs, "Decompiled outputs for 'real' data should be available."
        assert dec_outputs['real'], "The 'real' decompiled output list should not be empty."
        
        ref_output_data = ref_outputs['real'][0]
        dec_output_data = dec_outputs['real'][0]

        print("\n--- Reference Output (Real Data, Test Case 0) ---")
        print(json.dumps(ref_output_data, indent=2))
        print("--- Decompiled Output (Real Data, Test Case 0) ---")
        print(json.dumps(dec_output_data, indent=2))
        print("--- End Outputs ---\n")
        
        for i in range(len(ref_outputs['real'])): 
            assert diff_io(ref_outputs['real'][i], dec_outputs['real'][i]), \
                f"Decompiled 'real' output should match reference 'real' output. Ref: {ref_outputs['real'][i]}, Dec: {dec_outputs['real'][i]}"
    
    @pytest.mark.skipif(SKIP_REAL_TESTS, reason="Skipping real tests")
    def test_get_disassembly_reference_real(self, exebench_real_row):
        """Test get_disassembly for the reference 'real' data and print its output."""
        if exebench_real_row is None:
            pytest.skip("Skipping test as no suitable 'real' data row was found by the fixture.")

        evaluator = ExebenchEvaluator(exebench_real_row)

        available_types = evaluator.get_available_data_types()
        if 'real' not in available_types:
            pytest.skip(f"Skipping test as 'real' data is not available for row with func_name={evaluator.func_name}.")
        
        print(f"Testing get_disassembly (reference) for 'real' data, func_name={evaluator.func_name}")

        # Default test_case_idx=0 for disassembly compilation if not specified otherwise
        disassembly = evaluator.get_disassembly(data_type='real', is_reference=True, test_case_idx=0)
        
        expected_output = """
    4ce9:       f3 0f 1e fa             endbr64 
    4ced:       55                      push   %rbp
    4cee:       48 89 e5                mov    %rsp,%rbp
    4cf1:       48 89 7d f8             mov    %rdi,-0x8(%rbp)
    4cf5:       89 75 f4                mov    %esi,-0xc(%rbp)
    4cf8:       8b 45 f4                mov    -0xc(%rbp),%eax
    4cfb:       48 63 d0                movslq %eax,%rdx
    4cfe:       48 69 d2 67 66 66 66    imul   $0x66666667,%rdx,%rdx
    4d05:       48 c1 ea 20             shr    $0x20,%rdx
    4d09:       c1 fa 02                sar    $0x2,%edx
    4d0c:       c1 f8 1f                sar    $0x1f,%eax
    4d0f:       89 c1                   mov    %eax,%ecx
    4d11:       89 d0                   mov    %edx,%eax
    4d13:       29 c8                   sub    %ecx,%eax
    4d15:       83 c0 30                add    $0x30,%eax
    4d18:       89 c2                   mov    %eax,%edx
    4d1a:       48 8b 45 f8             mov    -0x8(%rbp),%rax
    4d1e:       88 10                   mov    %dl,(%rax)
    4d20:       8b 55 f4                mov    -0xc(%rbp),%edx
    4d23:       48 63 c2                movslq %edx,%rax
    4d26:       48 69 c0 67 66 66 66    imul   $0x66666667,%rax,%rax
    4d2d:       48 c1 e8 20             shr    $0x20,%rax
    4d31:       c1 f8 02                sar    $0x2,%eax
    4d34:       89 d6                   mov    %edx,%esi
    4d36:       c1 fe 1f                sar    $0x1f,%esi
    4d39:       29 f0                   sub    %esi,%eax
    4d3b:       89 c1                   mov    %eax,%ecx
    4d3d:       89 c8                   mov    %ecx,%eax
    4d3f:       c1 e0 02                shl    $0x2,%eax
    4d42:       01 c8                   add    %ecx,%eax
    4d44:       01 c0                   add    %eax,%eax
    4d46:       89 d1                   mov    %edx,%ecx
    4d48:       29 c1                   sub    %eax,%ecx
    4d4a:       89 c8                   mov    %ecx,%eax
    4d4c:       8d 50 30                lea    0x30(%rax),%edx
    4d4f:       48 8b 45 f8             mov    -0x8(%rbp),%rax
    4d53:       48 83 c0 01             add    $0x1,%rax
    4d57:       88 10                   mov    %dl,(%rax)
    4d59:       90                      nop
    4d5a:       5d                      pop    %rbp
    4d5b:       c3                      ret    

Disassembly of section .fini:"""

        assert evaluator.func_name in disassembly, f"Function name {evaluator.func_name} should be in the disassembly."

        disassembly = disassembly.split('<num2str>:')[1]

        print("\n--- Reference Disassembly (Real Data, Test Case 0 executable) ---")
        print(disassembly)
        print("--- End Reference Disassembly ---\n")
        
        assert disassembly, "Disassembly string should not be empty."
        
        # canonicalize white space 
        expected_output = re.sub(r'\s+', ' ', expected_output).strip()
        disassembly = re.sub(r'\s+', ' ', disassembly).strip()
        
        assert expected_output == disassembly, "Disassembly should match expected output."

    @pytest.mark.skipif(SKIP_REAL_TESTS, reason="Skipping real tests")
    def test_get_disassembly_decompiled_matches_reference_real(self, exebench_real_row):
        """Test that 'decompiled' disassembly (using original func_def) matches reference disassembly for 'real' data."""
        if exebench_real_row is None:
            pytest.skip("Skipping test as no suitable 'real' data row was found by the fixture.")

        evaluator = ExebenchEvaluator(exebench_real_row)

        available_types = evaluator.get_available_data_types()
        if 'real' not in available_types:
            pytest.skip(f"Skipping test as 'real' data is not available for row with func_name={evaluator.func_name}.")

        func_def = exebench_real_row.get('func_def')
        if not func_def:
            pytest.skip(f"Skipping test as 'func_def' is not available for row with func_name={evaluator.func_name}.")

        print(f"Testing disassembly: decompiled (with original func_def) vs reference for 'real' data, func_name={evaluator.func_name}")

        # Default test_case_idx=0 for disassembly compilation
        ref_disassembly = evaluator.get_disassembly(data_type='real', is_reference=True, test_case_idx=0)
        dec_disassembly = evaluator.get_disassembly(data_type='real', is_reference=False, func_def=func_def, test_case_idx=0)
        # dec_full_disassembly = evaluator.get_full_disassembly(data_type='real', is_reference=False, func_def=func_def, test_case_idx=0)
        
        # remove before <num2str>:
        ref_disassembly = ref_disassembly.split('<num2str>:')[1]
        dec_disassembly = dec_disassembly.split('<num2str>:')[1]
        # dec_full_disassembly = dec_full_disassembly.split('<num2str>:')[1]

        print("\n--- Reference Disassembly (Real Data, Test Case 0 executable) ---")
        print(ref_disassembly)
        print("--- 'Decompiled' Disassembly (using original func_def, Real Data, Test Case 0 executable) ---")
        print(dec_disassembly)
        print("--- End Disassemblies ---\n")
        
        assert ref_disassembly, "Reference disassembly string should not be empty."
        assert dec_disassembly, "Decompiled disassembly string should not be empty."
        assert ref_disassembly == dec_disassembly, \
            "'Decompiled' disassembly (with original func_def) should match reference disassembly."
    
    @pytest.mark.skipif(SKIP_REAL_TESTS, reason="Skipping real tests")
    def test_disassembly_optimization_levels_differ_real(self, exebench_real_row):
        """Test that -O0, -O2, and -O3 compiler flags produce different disassemblies for 'real' data; use -fno-inline"""
        if exebench_real_row is None:
            pytest.skip("Skipping test as no suitable 'real' data row was found by the fixture.")

        evaluator = ExebenchEvaluator(exebench_real_row)

        available_types = evaluator.get_available_data_types()
        if 'real' not in available_types:
            pytest.skip(f"Skipping test as 'real' data is not available for row with func_name={evaluator.func_name}.")

        print(f"Testing disassembly for different optimization levels, func_name={evaluator.func_name}")

        # Get disassembly with -O0 (baseline)
        dis_O0 = evaluator.get_disassembly(data_type='real', is_reference=True, compiler_flags="-O0 -fno-inline", test_case_idx=0)
        # Get disassembly with -O2
        dis_O2 = evaluator.get_disassembly(data_type='real', is_reference=True, compiler_flags="-O2 -fno-inline", test_case_idx=0)
        # Get disassembly with -O3
        dis_O3 = evaluator.get_disassembly(data_type='real', is_reference=True, compiler_flags="-O3 -fno-inline", test_case_idx=0)
        
        
        print("\n--- Disassembly with -O0 (Real Data) ---")
        print(dis_O0)
        print("\n--- Disassembly with -O2 (Real Data) ---")
        print(dis_O2)
        print("\n--- Disassembly with -O3 (Real Data) ---")
        print(dis_O3)
        print("--- End Disassemblies ---\n")

        assert dis_O0, "-O0 disassembly should not be empty."
        assert evaluator.func_name in dis_O0, f"Function name {evaluator.func_name} should be in -O0 disassembly."
        assert dis_O2, "-O2 disassembly should not be empty."
        assert evaluator.func_name in dis_O2, f"Function name {evaluator.func_name} should be in -O2 disassembly."
        assert dis_O3, "-O3 disassembly should not be empty."
        assert evaluator.func_name in dis_O3, f"Function name {evaluator.func_name} should be in -O3 disassembly."
        
        dis_O0 = dis_O0.split('<num2str>:')[1]
        dis_O2 = dis_O2.split('<num2str>:')[1]
        dis_O3 = dis_O3.split('<num2str>:')[1]

        assert dis_O2 != dis_O0, "-O2 disassembly should be different from -O0 disassembly."
        assert dis_O3 != dis_O0, "-O3 disassembly should be different from -O0 disassembly."
        assert dis_O3 != dis_O2, "-O3 disassembly should be different from -O2 disassembly (usually the case)."

    @pytest.mark.skipif(SKIP_SYNTH_TESTS, reason="Skipping synthetic tests")
    def test_decompile_executable(self, exebench_row):
        """Test the decompile_executable method to verify it can decompile a binary and extract functions."""
        # Initialize the evaluator
        evaluator = ExebenchEvaluator(exebench_row)
        
        # Compile a reference executable (synthetic data)
        evaluator.compile_reference(data_type='synthetic', dummy_func_idx=0)
        
        # Decompile the executable
        decompiled_funcs = evaluator.decompile_executable(data_type='synthetic')
        
        # Verify that we got a dictionary of decompiled functions
        assert isinstance(decompiled_funcs, dict), "decompile_executable should return a dictionary"
        assert len(decompiled_funcs) > 0, "Should have found at least one decompiled function"
        
        # Check that a header file is included
        assert 'header' in decompiled_funcs, "Header file should be included in the output"
        
        # Check that functions dictionary exists and contains functions
        assert 'functions' in decompiled_funcs, "Functions dictionary should exist in the output"
        assert len(decompiled_funcs['functions']) > 0, "Functions dictionary should not be empty"
        
        # Print function names found
        print(f"Function name being searched: {evaluator.func_name}")
        print(f"Decompiled functions: {list(decompiled_funcs['functions'].keys())}")
        
        # Check that the matching function was automatically included in the result
        assert 'matching_function' in decompiled_funcs, "decompile_executable should now include matching_function in the result"
        matching_func = decompiled_funcs['matching_function']
        
        # Verify the matching function is correct
        assert matching_func is not None, f"Could not find an exact match for function '{evaluator.func_name}'"
        assert matching_func['name'] == evaluator.func_name, "Function name should match exactly"
            
        # Verify structure of the matching function
        assert 'code' in matching_func, "Matching function should contain 'code'"
        assert 'address' in matching_func, "Matching function should contain 'address'"
        assert 'file_path' in matching_func, "Matching function should contain 'file_path'"

        # Print the match details
        print(f"\nFound exact matching function: {matching_func['name']}")
        print(f"Original function name: {evaluator.func_name}")
        print(f"\nDecompiled code:")

        pprint.pprint(matching_func)
        
        # Verify that there's actual code content in the decompiled function
        assert matching_func['code'].strip(), "Decompiled code should not be empty"
        
        # For backward compatibility, ensure find_decompiled_function still works separately
        direct_matching_func = evaluator.find_decompiled_function(decompiled_funcs=decompiled_funcs, data_type='synthetic')
        assert direct_matching_func is not None, "find_decompiled_function should still work separately"
        assert direct_matching_func['name'] == evaluator.func_name, "Function name from direct call should match exactly"


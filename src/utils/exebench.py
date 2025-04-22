import os
import json
import math
import tempfile
import subprocess
import re
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional, Any

class CompileAndLinkAssembler:
    """Class to compile and link code."""
    
    def __call__(self, c_deps, dummy_func, func_c_signature, func_def, cpp_wrapper, compiler_flags=None) -> Path:
        """Compile and link code to create an executable.
        
        Args:
            c_deps: C dependencies (includes, typedefs, etc.)
            dummy_func: Dummy function implementations
            func_c_signature: Function signature
            func_def: Function definition
            cpp_wrapper: C++ wrapper code
            compiler_flags: Optional compiler flags
            
        Returns:
            Path to the compiled executable
        """
        # Create a single C file with all definitions, declarations, and implementations
        combined_header = f"""
// Forward declarations and type definitions
{c_deps}

// Dummy function implementations
{dummy_func}

// Main function implementation
{func_def}
"""
        # Save this to a header file
        with self._get_tmp_path(content=combined_header, suffix='.h') as header_file:
            # Modify the wrapper to directly include our custom header file
            # Replace the include path in the wrapper with our header file path
            modified_cpp_wrapper = re.sub(
                r'#include\s+\"[^\"]+\.c\"',  # Match any #include "*.c" pattern
                f'#include "{header_file}"',
                cpp_wrapper
            )
            
            # Write the modified wrapper to a file
            with self._get_tmp_path(content=modified_cpp_wrapper, suffix='.cpp') as cpp_file:
                # Create the final executable by compiling just the wrapper
                with self._get_tmp_path(content=None, suffix='.x', delete=False) as executable_path:
                    # Prepare compiler flags
                    flags = compiler_flags or "-O2"
                    
                    # Compile directly to executable using fcommon flag
                    cmd = f'g++ -fpermissive -fcommon {flags} -o {executable_path} {cpp_file}'
                    stdout, stderr = self._run_command(cmd)
                    
                    # Check for errors but exclude warnings about bool redefinition
                    if stderr and "error:" in stderr:
                        print(f"Compilation failed: {stderr}")
                        raise RuntimeError(f"Command failed with errors: {stderr}")
                    
                    # Ensure the file is executable
                    os.chmod(executable_path, 0o755)
        
        return Path(executable_path)
    
    def _get_tmp_path(self, content=None, suffix=None, delete=True):
        """Create a temporary file with optional content."""
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        
        if content is not None:
            with open(path, 'w') as f:
                f.write(content)
        
        if delete:
            return path
        else:
            return path
    
    def _run_command(self, cmd, timeout=30):
        """Run a shell command and return stdout and stderr."""
        process = subprocess.Popen(
            cmd, 
            shell=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE
        )
        
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            stdout = stdout.decode('utf-8')
            stderr = stderr.decode('utf-8')
            return stdout, stderr
        except subprocess.TimeoutExpired:
            process.kill()
            raise TimeoutError(f"Command timed out: {cmd}")


def diff_io(observed_output, expected_output) -> bool:
    """Compare two outputs for equality.
    
    Args:
        observed_output: The output to check
        expected_output: The expected output
        
    Returns:
        True if outputs match, False otherwise
    """
    if type(observed_output) is not type(expected_output):
        return False
    
    if isinstance(observed_output, list):
        if len(observed_output) != len(expected_output):
            return False
        for e1, e2 in zip(observed_output, expected_output):
            ok = diff_io(e1, e2)
            if not ok:
                return False
    elif isinstance(observed_output, dict):
        for key in observed_output:
            if key not in expected_output:
                return False
            ok = diff_io(observed_output[key], expected_output[key])
            if not ok:
                return False
    elif isinstance(observed_output, float):
        ok = math.isclose(observed_output, expected_output)
        if not ok:
            return False
    else:
        ok = observed_output == expected_output
        if not ok:
            return False
    
    return True


def exebench_dict_to_dict(exebench_dict):
    """Convert ExeBench dictionary format to standard Python dictionary."""
    if isinstance(exebench_dict, dict):
        # If it's already a dict, just return it
        return exebench_dict
    
    # Parse the dictionary string
    try:
        # Handle the case where it's a JSON string
        return json.loads(exebench_dict)
    except (json.JSONDecodeError, TypeError):
        # Handle the case where it's a Python dict literal string
        try:
            # This is unsafe but ExeBench data should be trusted
            return eval(exebench_dict)
        except:
            # If all else fails, return the original
            return exebench_dict


class ExebenchEvaluator:
    """Evaluator for ExeBench data that handles both synthetic and real data."""
    
    def __init__(self, exebench_row):
        """Initialize the evaluator with an ExeBench row.
        
        Args:
            exebench_row: A row from the ExeBench dataset
        """
        self.row = exebench_row
        self.func_def = exebench_row.get('func_def')
        self.func_head_types = exebench_row.get('func_head_types')
        self.func_name = exebench_row.get('fname')
        
        # Store data for both types
        self.synthetic = {
            'deps': exebench_row.get('synth_deps'),
            'io_pairs': exebench_row.get('synth_io_pairs'),
            'exe_wrapper': exebench_row.get('synth_exe_wrapper'),
            'available': False,
            'compiled_reference': None,
            'reference_outputs': None
        }
        
        self.real = {
            'deps': exebench_row.get('real_deps'),
            'io_pairs': exebench_row.get('real_io_pairs'),
            'exe_wrapper': exebench_row.get('real_exe_wrapper'),
            'available': False,
            'compiled_reference': None,
            'reference_outputs': None
        }
        
        # Check availability
        self.synthetic['available'] = all([
            self.synthetic['deps'], 
            self.synthetic['io_pairs'], 
            self.synthetic['exe_wrapper']
        ])
        
        self.real['available'] = all([
            self.real['deps'], 
            self.real['io_pairs'], 
            self.real['exe_wrapper']
        ])
        
        # Initialize compiler
        self.compiler = CompileAndLinkAssembler()
        
        # Cache for compiled executables
        self._cache = {}
    
    def get_available_data_types(self) -> List[str]:
        """Get the available data types for this row.
        
        Returns:
            List of available data types ('synthetic', 'real')
        """
        available = []
        if self.synthetic['available']:
            available.append('synthetic')
        if self.real['available']:
            available.append('real')
        return available
    
    def compile_reference(self, data_type='both', compiler_flags=None, dummy_func_idx=0) -> Dict[str, Path]:
        """Compile reference implementation.
        
        Args:
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            dummy_func_idx: Index of dummy function to use (default: 0)
            
        Returns:
            Dictionary mapping data type to executable path
        """
        results = {}
        
        if data_type in ['synthetic', 'both'] and self.synthetic['available']:
            cache_key = f"reference_synthetic_{compiler_flags}_{dummy_func_idx}"
            if cache_key in self._cache:
                executable_path = self._cache[cache_key]
            else:
                executable_path = self._compile_implementation(
                    self.synthetic['deps'],
                    self.synthetic['io_pairs']['dummy_funcs'][dummy_func_idx],
                    self.func_head_types,
                    self.func_def,
                    self.synthetic['exe_wrapper'],
                    compiler_flags
                )
                self._cache[cache_key] = executable_path
            
            self.synthetic['compiled_reference'] = executable_path
            results['synthetic'] = executable_path
        
        if data_type in ['real', 'both'] and self.real['available']:
            cache_key = f"reference_real_{compiler_flags}_{dummy_func_idx}"
            if cache_key in self._cache:
                executable_path = self._cache[cache_key]
            else:
                executable_path = self._compile_implementation(
                    self.real['deps'],
                    self.real['io_pairs']['dummy_funcs'][dummy_func_idx],
                    self.func_head_types,
                    self.func_def,
                    self.real['exe_wrapper'],
                    compiler_flags
                )
                self._cache[cache_key] = executable_path
            
            self.real['compiled_reference'] = executable_path
            results['real'] = executable_path
        
        return results
    
    def compile_decompiled(self, decompiled_func, data_type='both', compiler_flags=None, dummy_func_idx=0) -> Dict[str, Path]:
        """Compile decompiled implementation.
        
        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            dummy_func_idx: Index of dummy function to use (default: 0)
            
        Returns:
            Dictionary mapping data type to executable path
        """
        results = {}
        
        if data_type in ['synthetic', 'both'] and self.synthetic['available']:
            cache_key = f"decompiled_synthetic_{hash(decompiled_func)}_{compiler_flags}_{dummy_func_idx}"
            if cache_key in self._cache:
                executable_path = self._cache[cache_key]
            else:
                executable_path = self._compile_implementation(
                    self.synthetic['deps'],
                    self.synthetic['io_pairs']['dummy_funcs'][dummy_func_idx],
                    self.func_head_types,
                    decompiled_func,
                    self.synthetic['exe_wrapper'],
                    compiler_flags
                )
                self._cache[cache_key] = executable_path
            
            results['synthetic'] = executable_path
        
        if data_type in ['real', 'both'] and self.real['available']:
            cache_key = f"decompiled_real_{hash(decompiled_func)}_{compiler_flags}_{dummy_func_idx}"
            if cache_key in self._cache:
                executable_path = self._cache[cache_key]
            else:
                executable_path = self._compile_implementation(
                    self.real['deps'],
                    self.real['io_pairs']['dummy_funcs'][dummy_func_idx],
                    self.func_head_types,
                    decompiled_func,
                    self.real['exe_wrapper'],
                    compiler_flags
                )
                self._cache[cache_key] = executable_path
            
            results['real'] = executable_path
        
        return results
    
    def _compile_implementation(self, deps, dummy_func, func_signature, func_def, wrapper, compiler_flags) -> Path:
        """Compile an implementation.
        
        Args:
            deps: C dependencies
            dummy_func: Dummy function implementations
            func_signature: Function signature
            func_def: Function definition
            wrapper: C++ wrapper code
            compiler_flags: Optional compiler flags
            
        Returns:
            Path to the compiled executable
        """
        return self.compiler(
            deps, 
            dummy_func, 
            func_signature, 
            func_def, 
            wrapper, 
            compiler_flags
        )
    
    def get_reference_outputs(self, data_type='both', test_case_idx=None, compiler_flags=None) -> Dict[str, Any]:
        """Get outputs from reference implementation.
        
        Args:
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Optional index of test case to run (None for all)
            dummy_func_idx: Index of dummy function to use (default: 0)
            compiler_flags: Optional compiler flags
            
        Returns:
            Dictionary mapping data type to outputs
        """
        results = {}
        
        # Always compile reference to ensure we have the latest
        executables = self.compile_reference(data_type, compiler_flags, test_case_idx)
        
        if 'synthetic' in executables and data_type in ['synthetic', 'both']:
            outputs = self._get_outputs(
                executables['synthetic'],
                self.synthetic['io_pairs']['input'],
                test_case_idx
            )
            
            # Cache the outputs for future use
            if test_case_idx is None:
                self.synthetic['reference_outputs'] = outputs
            
            results['synthetic'] = outputs
        
        if 'real' in executables and data_type in ['real', 'both']:
            outputs = self._get_outputs(
                executables['real'],
                self.real['io_pairs']['input'],
                test_case_idx
            )
            
            # Cache the outputs for future use
            if test_case_idx is None:
                self.real['reference_outputs'] = outputs
            
            results['real'] = outputs
        
        return results
    
    def get_decompiled_outputs(self, decompiled_func, data_type='both', test_case_idx=None, compiler_flags=None) -> Dict[str, Any]:
        """Get outputs from decompiled implementation.
        
        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            test_case_idx: Optional index of test case to run (None for all)
            dummy_func_idx: Index of dummy function to use (default: 0)
            compiler_flags: Optional compiler flags
            
        Returns:
            Dictionary mapping data type to outputs
        """
        results = {}
        
        # Compile decompiled implementation
        executables = self.compile_decompiled(decompiled_func, data_type, compiler_flags, test_case_idx)
        
        if 'synthetic' in executables and data_type in ['synthetic', 'both']:
            outputs = self._get_outputs(
                executables['synthetic'],
                self.synthetic['io_pairs']['input'],
                test_case_idx
            )
            results['synthetic'] = outputs
        
        if 'real' in executables and data_type in ['real', 'both']:
            outputs = self._get_outputs(
                executables['real'],
                self.real['io_pairs']['input'],
                test_case_idx
            )
            results['real'] = outputs
        
        return results
    
    def _get_outputs(self, executable, test_cases, test_case_idx=None) -> List[Any]:
        """Get outputs from an executable.
        
        Args:
            executable: Path to the executable
            test_cases: List of test cases
            test_case_idx: Optional index or list of indices of test cases to run (None for all)
            
        Returns:
            List of outputs
        """
        if test_case_idx is None:
            # Run all test cases
            outputs = []
            for test_case in test_cases:
                output = self._run_test_case(executable, test_case)
                outputs.append(output)
            return outputs
        elif isinstance(test_case_idx, (list, tuple)):
            # Run specific test cases
            outputs = []
            for idx in test_case_idx:
                test_case = test_cases[idx]
                output = self._run_test_case(executable, test_case)
                outputs.append(output)
            return outputs
        else:
            # Run a single test case
            test_case = test_cases[test_case_idx]
            return [self._run_test_case(executable, test_case)]
    
    def _run_test_case(self, executable, test_case) -> Any:
        """Run a single test case.
        
        Args:
            executable: Path to the executable
            test_case: Test case to run
            
        Returns:
            Output from the test case
        """
        # Convert test case to dictionary if needed
        input_dict = exebench_dict_to_dict(test_case)
        
        # Create temporary input file
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            input_path = f.name
            json.dump(input_dict, f)
        
        # Create output file path
        output_path = input_path.replace('.json', '-out.json')
        
        try:
            # Run the executable
            cmd = f'{executable} {input_path} {output_path}'
            subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Read the output
            with open(output_path, 'r') as f:
                output = json.load(f)
            
            return output
        finally:
            # Clean up temporary files
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)
    
    def compare_outputs(self, reference_outputs, decompiled_outputs) -> Tuple[bool, float, Dict]:
        """Compare outputs between reference and decompiled implementations.
        
        Args:
            reference_outputs: Outputs from reference implementation
            decompiled_outputs: Outputs from decompiled implementation
            
        Returns:
            Tuple of (success, percentage, comparison_data)
        """
        if len(reference_outputs) != len(decompiled_outputs):
            return False, 0.0, {
                'error': 'Mismatched number of outputs',
                'reference_count': len(reference_outputs),
                'decompiled_count': len(decompiled_outputs)
            }
        
        # Compare each output
        correct = 0
        comparison_data = []
        
        for i, (ref, dec) in enumerate(zip(reference_outputs, decompiled_outputs)):
            is_equal = diff_io(ref, dec)
            comparison_data.append({
                'test_case_idx': i,
                'match': is_equal,
                'reference': ref,
                'decompiled': dec
            })
            
            if is_equal:
                correct += 1
        
        # Calculate percentage
        percentage = correct / len(reference_outputs) * 100.0
        
        # Overall success
        success = correct == len(reference_outputs)
        
        return success, percentage, {
            'comparisons': comparison_data,
            'correct': correct,
            'total': len(reference_outputs)
        }
    
    def evaluate_functional_correctness(self, decompiled_func, data_type='both', compiler_flags=None) -> Dict[str, Any]:
        """Evaluate functional correctness of decompiled function.
        
        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            
        Returns:
            Dictionary with evaluation results
        """
        results = {}
        
        # Use evaluate_all_test_cases to run all tests
        test_results = self.evaluate_all_test_cases(decompiled_func, data_type, compiler_flags)
        
        # Process results for each data type
        for data_type_key, type_results in test_results.items():
            # Calculate success metrics
            total_tests = len(type_results)
            correct_tests = sum(1 for _, is_equal in type_results if is_equal)
            
            # Calculate percentage
            percentage = (correct_tests / total_tests * 100.0) if total_tests > 0 else 0.0
            
            # Overall success
            success = correct_tests == total_tests
            
            # Create detailed comparison data
            comparison_data = {
                'comparisons': [
                    {
                        'test_case_idx': idx,
                        'match': is_equal
                    }
                    for idx, is_equal in type_results
                ],
                'correct': correct_tests,
                'total': total_tests
            }
            
            results[data_type_key] = {
                'success': success,
                'percentage': percentage,
                'comparison_data': comparison_data
            }
        
        # Combined result if both are available
        if 'synthetic' in results and 'real' in results:
            synthetic_percentage = results['synthetic']['percentage']
            real_percentage = results['real']['percentage']
            
            # Simple average for now, could be weighted
            combined_percentage = (synthetic_percentage + real_percentage) / 2.0
            
            results['combined'] = {
                'success': results['synthetic']['success'] and results['real']['success'],
                'percentage': combined_percentage
            }
        
        return results
    
    def evaluate_specific_test_cases(self, decompiled_func, test_case_indices, data_type='both', compiler_flags=None) -> Dict[str, List[Tuple[int, bool]]]:
        """Run specific test cases and return results for each.
        
        Args:
            decompiled_func: Decompiled function definition
            test_case_indices: List of test case indices to run
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            
        Returns:
            Dictionary mapping data type to list of (index, result) tuples
        """
        results = {}
        
        for data_type_key in (data_type if data_type != 'both' else ['synthetic', 'real']):
            if data_type_key not in self.get_available_data_types():
                continue
            
            test_results = []
            
            for idx in test_case_indices:
                # Get reference output for this test case
                ref_outputs = self.get_reference_outputs(
                    data_type=data_type_key, 
                    test_case_idx=idx,
                    compiler_flags=compiler_flags
                )
                
                # Get decompiled output for this test case
                dec_outputs = self.get_decompiled_outputs(
                    decompiled_func,
                    data_type=data_type_key,
                    test_case_idx=idx,
                    compiler_flags=compiler_flags
                )
                
                # Compare outputs
                is_equal = diff_io(
                    ref_outputs[data_type_key][0],  # First (only) output for this test case
                    dec_outputs[data_type_key][0]   # First (only) output for this test case
                )
                
                test_results.append((idx, is_equal))
            
            results[data_type_key] = test_results
        
        return results
    
    def evaluate_all_test_cases(self, decompiled_func, data_type='both', compiler_flags=None) -> Dict[str, List[Tuple[int, bool]]]:
        """Run all test cases and return results for each.
        
        Args:
            decompiled_func: Decompiled function definition
            data_type: 'synthetic', 'real', or 'both'
            compiler_flags: Optional compiler flags
            
        Returns:
            Dictionary mapping data type to list of (index, result) tuples
        """
        results = {}
        
        for data_type_key in (data_type if data_type != 'both' else ['synthetic', 'real']):
            if data_type_key not in self.get_available_data_types():
                continue
            
            # Get all test cases for this data type
            if data_type_key == 'synthetic':
                test_cases = self.synthetic['io_pairs']['input']
            else:  # real
                test_cases = self.real['io_pairs']['input']
            
            # Create a list of all test case indices
            test_case_indices = list(range(len(test_cases)))
            
            # Use evaluate_specific_test_cases to run all test cases
            test_results = self.evaluate_specific_test_cases(
                decompiled_func,
                test_case_indices,
                data_type=data_type_key,
                compiler_flags=compiler_flags
            )
            
            results[data_type_key] = test_results[data_type_key]
        
        return results
    
    def get_disassembly(self, executable=None, data_type='synthetic') -> str:
        """Get disassembly for the main function.
        
        Args:
            executable: Optional path to executable (uses reference if None)
            data_type: 'synthetic' or 'real'
            
        Returns:
            Disassembly string
        """
        if executable is None:
            # Use reference executable
            if data_type == 'synthetic' and self.synthetic['available']:
                if self.synthetic['compiled_reference'] is None:
                    self.compile_reference(data_type='synthetic')
                executable = self.synthetic['compiled_reference']
            elif data_type == 'real' and self.real['available']:
                if self.real['compiled_reference'] is None:
                    self.compile_reference(data_type='real')
                executable = self.real['compiled_reference']
            else:
                raise ValueError(f"Data type {data_type} not available")
        
        return self._get_disassembly_funcname(executable, self.func_name)
    
    def _get_disassembly_funcname(self, executable, func_name) -> str:
        """Get disassembly for a specific function.
        
        Args:
            executable: Path to executable
            func_name: Name of function to disassemble
            
        Returns:
            Disassembly string
        """
        cmd = f"objdump --disassemble={func_name} {executable}"
        process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        
        if process.returncode != 0:
            raise RuntimeError(f"Failed to disassemble {func_name}: {stderr.decode('utf-8')}")
        
        return stdout.decode('utf-8')
    
    def get_all_disassembly(self, executable=None, data_type='synthetic') -> str:
        """Get complete disassembly.
        
        Args:
            executable: Optional path to executable (uses reference if None)
            data_type: 'synthetic' or 'real'
            
        Returns:
            Disassembly string
        """
        if executable is None:
            # Use reference executable
            if data_type == 'synthetic' and self.synthetic['available']:
                if self.synthetic['compiled_reference'] is None:
                    self.compile_reference(data_type='synthetic')
                executable = self.synthetic['compiled_reference']
            elif data_type == 'real' and self.real['available']:
                if self.real['compiled_reference'] is None:
                    self.compile_reference(data_type='real')
                executable = self.real['compiled_reference']
            else:
                raise ValueError(f"Data type {data_type} not available")
        
        cmd = f"objdump -d {executable}"
        process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()
        
        if process.returncode != 0:
            raise RuntimeError(f"Failed to disassemble executable: {stderr.decode('utf-8')}")
        
        return stdout.decode('utf-8')
    
    def clear_cache(self):
        """Clear the cache of compiled executables."""
        # Remove all cached executables
        for path in self._cache.values():
            if os.path.exists(path):
                os.remove(path)
        
        # Clear the cache dictionary
        self._cache = {}
        
        # Reset compiled references
        self.synthetic['compiled_reference'] = None
        self.real['compiled_reference'] = None
        self.synthetic['reference_outputs'] = None
        self.real['reference_outputs'] = None

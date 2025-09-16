#!/usr/bin/env python3
"""
Fixed Simple Tracker for Your Data Structure

This works with your specific data structure where:
- Each result is a dict with keys like "0", "1", "2", etc.
- Each result contains: "prompt", "generation", "extracted_function", plus evaluation results
- The prompt→generation relationship is directly stored in each result
"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

class FixedSimpleTracker:
    """
    Tracker that works with your specific data structure where results are stored as:
    
    row["edit_results_{i}"] = {
        "0": {"prompt": "...", "generation": "...", "extracted_function": "...", "io_correct": True, ...},
        "1": {"prompt": "...", "generation": "...", "extracted_function": "...", "io_correct": False, ...},
        ...
    }
    """
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.viz_dir = os.path.join(output_dir, "visualizations")
        os.makedirs(self.viz_dir, exist_ok=True)
    
    def extract_and_visualize_row(self, row, cfg):
        """Extract generation data from your specific row format"""
        function_name = row.get('fname', 'unknown')
        
        # Get the reference function from the row (not from individual results)
        reference_func = row.get('func_def', '[Reference function not available]')
        
        # Find how many iterations actually ran and determine trajectory success
        max_iteration = 0
        trajectory_successful = False
        successful_iteration = None
        
        # First check if the initial results were already successful
        initial_success = False
        if cfg.results_column_name and cfg.results_column_name in row:
            initial_results = row[cfg.results_column_name]
            if isinstance(initial_results, dict):
                # Check if any initial result was successful according to early_stop_strategy
                for result in initial_results.values():
                    if cfg.early_stop_strategy == "io_correct" and result.get("io_correct", False):
                        initial_success = True
                        break
                    elif cfg.early_stop_strategy == "c_dist" and result.get("c_dist", float('inf')) == 0:
                        initial_success = True
                        break
        
        for i in range(1, cfg.search_depth + 1):  # Start from 1 since your iterations start at 1
            if f"edit_results_{i}" in row:
                max_iteration = i
                # Check if this iteration was successful
                success_key = f"edit_step_successful_{i}"
                if row.get(success_key, False):
                    trajectory_successful = True
                    successful_iteration = i
                    break  # Early stopping - no more iterations after success
            else:
                # Check if there's a success flag without corresponding results
                success_key = f"edit_step_successful_{i}"
                if success_key in row:
                    success_value = row.get(success_key, False)
                    print(f"   🚨 INCONSISTENCY: {success_key} = {success_value} but edit_results_{i} missing!")
                    if success_value:
                        trajectory_successful = True
                        successful_iteration = i
                        # Don't break - we want to see if later iterations exist
        
        if max_iteration == 0 and not trajectory_successful:
            return  # No iterations ran and not successful
        
        # Special case: if trajectory is successful but no iterations were actually executed,
        # it means the initial results were already successful
        if max_iteration == 0 and trajectory_successful:
            print(f"   ✅ SUCCESS: Initial results were already successful, no search iterations needed")
            # We'll still visualize the initial generation as successful
        
        # Debug logging for trajectory analysis
        print(f"\n🔍 Analyzing {function_name}:")
        print(f"   Initial results successful: {initial_success}")
        print(f"   Max iteration executed: {max_iteration}")
        print(f"   Trajectory successful: {trajectory_successful}")
        print(f"   Successful at iteration: {successful_iteration}")
        print(f"   Early stopping occurred: {trajectory_successful and successful_iteration < cfg.search_depth}")
        
        # Check what columns this row actually has
        available_edit_columns = [col for col in row.index if col.startswith('edit_results_')]
        available_success_columns = [col for col in row.index if col.startswith('edit_step_successful_')]
        print(f"   📋 Available edit_results columns: {available_edit_columns}")
        print(f"   📋 Available edit_step_successful columns: {available_success_columns}")
        
        # Count total generations that will be visualized
        total_gens = 0
        if cfg.results_column_name and cfg.results_column_name in row:
            initial_results = row[cfg.results_column_name]
            if isinstance(initial_results, dict):
                total_gens += len(initial_results)
            elif isinstance(initial_results, list):
                total_gens += len(initial_results)
        
        for i in range(1, max_iteration + 1):
            results = row.get(f"edit_results_{i}", {})
            if isinstance(results, dict):
                total_gens += len(results)
        
        print(f"   Total generations to visualize: {total_gens}")
        
        if total_gens <= 1:
            print(f"   ⚠️  WARNING: Only {total_gens} generation(s) found. This might indicate:")
            print(f"      - Early stopping after initial success")
            print(f"      - Missing edit iteration data")
            print(f"      - Configuration issue with beam search parameters")
        
        # Extract all generation data
        all_generations = []
        
        # Add initial generations (from the original results)
        if cfg.results_column_name and cfg.results_column_name in row:
            initial_results = row[cfg.results_column_name]
            initial_generations = row.get(cfg.edit_input_column, [])
            
            print(f"   📊 Initial results type: {type(initial_results)}, count: {len(initial_results) if hasattr(initial_results, '__len__') else 'N/A'}")
            print(f"   📝 Initial generations type: {type(initial_generations)}, count: {len(initial_generations) if hasattr(initial_generations, '__len__') else 'N/A'}")
            
            # Handle the case where initial results might be a dict or list
            if isinstance(initial_results, dict):
                for key, result in initial_results.items():
                    idx = int(key) if isinstance(key, str) and key.isdigit() else key
                    
                    # Get the initial generation
                    if isinstance(initial_generations, list) and idx < len(initial_generations):
                        code = initial_generations[idx]
                    elif isinstance(initial_generations, dict) and str(idx) in initial_generations:
                        code = initial_generations[str(idx)]
                    else:
                        code = result.get('extracted_function', result.get('generation', '[Unknown code]'))
                    
                    # Initial generations are part of successful trajectory if trajectory was successful
                    node_successful = trajectory_successful
                    
                    gen_data = {
                        'id': f"gen_0_{idx}",  # Use visualizer's expected format
                        'parent_id': None,
                        'iteration': 0,
                        'beam_rank': idx,
                        'code': code,
                        'prompt': "[Initial generation]",
                        'result': self._extract_reward_metrics(result, reference_func),
                        'reward': self._compute_reward(self._extract_reward_metrics(result, reference_func), cfg),
                        'selected': idx < cfg.search_beam_width if max_iteration > 0 else True,  # Selected based on beam width
                        'trajectory_successful': trajectory_successful,
                        'successful_iteration': successful_iteration,
                        'node_successful': node_successful
                    }
                    all_generations.append(gen_data)
            elif isinstance(initial_results, list):
                # Handle list format
                for idx, result in enumerate(initial_results):
                    if isinstance(initial_generations, list) and idx < len(initial_generations):
                        code = initial_generations[idx]
                    else:
                        code = result.get('extracted_function', result.get('generation', '[Unknown code]'))
                    
                    # Initial generations are part of successful trajectory if trajectory was successful
                    node_successful = trajectory_successful
                    
                    gen_data = {
                        'id': f"gen_0_{idx}",  # Use visualizer's expected format
                        'parent_id': None,
                        'iteration': 0,
                        'beam_rank': idx,
                        'code': code,
                        'prompt': "[Initial generation]",
                        'result': self._extract_reward_metrics(result, reference_func),
                        'reward': self._compute_reward(self._extract_reward_metrics(result, reference_func), cfg),
                        'selected': idx < cfg.search_beam_width if max_iteration > 0 else True,  # Selected based on beam width
                        'trajectory_successful': trajectory_successful,
                        'successful_iteration': successful_iteration,
                        'node_successful': node_successful
                    }
                    all_generations.append(gen_data)
        
        # Extract generations from each iteration
        for iteration in range(1, max_iteration + 1):
            results = row.get(f"edit_results_{iteration}", {})
            if not isinstance(results, dict):
                print(f"   ⚠️  Skipping iteration {iteration}: edit_results_{iteration} not found or not a dict")
                continue
            
            print(f"   🔄 Processing iteration {iteration}: {len(results)} results found")
            
            # Check if this iteration was successful
            success_key = f"edit_step_successful_{iteration}"
            iteration_successful = row.get(success_key, False)
            print(f"      Success status: {success_key} = {iteration_successful}")
                
            # Get parent generations from previous iteration
            prev_generations = [g for g in all_generations if g['iteration'] == iteration - 1]
            
            # Debug parent-child relationships
            selected_parents = [g for g in prev_generations if g.get('selected', False)]
            if not selected_parents:
                selected_parents = prev_generations
            print(f"      Available parents: {len(selected_parents)}")
            print(f"      Children per parent: {len(results) // len(selected_parents) if selected_parents else 0}")
            if selected_parents:
                print(f"      Parent IDs: {[p['id'] for p in selected_parents[:3]]}{'...' if len(selected_parents) > 3 else ''}")
            
            for key, result in results.items():
                idx = int(key) if isinstance(key, str) and key.isdigit() else key
                
                # Extract data from your result structure - the current search.py stores everything in result
                code = result.get('extracted_function', result.get('generation', '[Unknown code]'))
                prompt = result.get('prompt', '[No prompt found]')
                
                # NEW: Use the explicit parent_generation field if available (from updated search.py)
                parent_generation = result.get('parent_generation')
                if parent_generation:
                    # Find the parent ID by matching the parent_generation code to prev_generations
                    parent_id = self._find_parent_by_generation_code(parent_generation, prev_generations)
                    if cfg.debug:
                        print(f"         🎯 Using explicit parent_generation: {parent_generation[:50]}...")
                else:
                    # Fallback to the old logic for backward compatibility
                    total_children = len(results)
                    parent_id = self._find_parent_id(prompt, prev_generations, idx, cfg, total_children)
                    if cfg.debug:
                        print(f"         ⚠️  Using fallback parent matching logic")
                
                # Debug logging for parent-child relationships
                if cfg.debug and parent_id:
                    print(f"         Child {idx} -> Parent {parent_id}")
                    if prompt and len(prompt) > 50:
                        print(f"         Prompt preview: {prompt[:100]}...")
                    
                    # Additional diagnostic: show what parent code we think this should match
                    matched_parent = next((p for p in prev_generations if p['id'] == parent_id), None)
                    if matched_parent and matched_parent.get('code'):
                        parent_preview = matched_parent['code'][:100].replace('\n', '\\n')
                        print(f"         Expected parent code: {parent_preview}...")
                        
                    # Check if the prompt actually contains this parent code
                    # The parent code might be embedded in the prompt template, so check more flexibly
                    parent_code_normalized = ''.join(matched_parent['code'].split()).lower()
                    prompt_normalized = ''.join(prompt.split()).lower()
                    
                    if parent_code_normalized in prompt_normalized:
                        print(f"         ✅ Parent code found in prompt")
                    else:
                        # Try checking just the function signature for a more lenient match
                        parent_lines = matched_parent['code'].split('\n')
                        if parent_lines:
                            first_line_normalized = ''.join(parent_lines[0].split()).lower()
                            if first_line_normalized in prompt_normalized:
                                print(f"         ✅ Parent function signature found in prompt")
                            else:
                                print(f"         ❌ Parent code NOT found in prompt - possible mismatch!")
                                print(f"         🚨 This indicates a data integrity issue")
                                # Additional debug info
                                print(f"         🔍 Parent code start: {matched_parent['code'][:100]}...")
                                print(f"         🔍 Prompt contains: ...{prompt[200:300]}...")
                
                # Ensure parent_id is in the correct format or None for root
                if parent_id and not parent_id.startswith('gen_'):
                    parent_id = f"gen_{iteration-1}_0"  # Fallback to expected format
                
                # Compute reward - need to create a clean dict for reward calculation
                reward_dict = self._extract_reward_metrics(result, reference_func)
                reward = self._compute_reward(reward_dict, cfg)
                
                # Add Ghidra input to metrics if available
                ghidra_input = result.get('ghidra_input')
                if ghidra_input:
                    reward_dict['ghidra_input'] = ghidra_input
                
                # Determine if selected (this is approximate - you could make it more precise)
                selected = idx < cfg.search_beam_width
                
                # Determine if this node is part of a successful trajectory
                # A node is successful if the trajectory is successful AND this iteration is at or before the successful iteration
                node_successful = trajectory_successful and (successful_iteration is None or iteration <= successful_iteration)
                
                gen_data = {
                    'id': f"gen_{iteration}_{idx}",  # Use visualizer's expected format
                    'parent_id': parent_id,
                    'iteration': iteration,
                    'beam_rank': idx,
                    'code': code,
                    'prompt': prompt,
                    'result': reward_dict,  # Use cleaned metrics for visualization
                    'reward': reward,
                    'selected': selected,
                    'trajectory_successful': trajectory_successful,
                    'successful_iteration': successful_iteration,
                    'node_successful': node_successful
                }
                all_generations.append(gen_data)
        
        # Create visualization for this function
        self._create_visualization(function_name, all_generations)
    
    def _find_parent_id(self, prompt: str, prev_generations: List[Dict], child_idx: int, cfg, total_children: int) -> Optional[str]:
        """
        Try to determine which parent generated this child by analyzing the prompt content.
        
        The prompt should contain the parent's code, so we can match it against the parent generations.
        If that fails, we fall back to beam expansion logic.
        
        Args:
            prompt: The prompt used to generate this child 
            prev_generations: All generations from previous iteration
            child_idx: Index of this child in the current iteration (0-based)
            cfg: Configuration with search parameters
            total_children: Actual number of children generated in this iteration
        """
        if not prev_generations:
            return None
        
        # Get the selected parents (those marked as 'selected' from previous iteration)
        selected_parents = [g for g in prev_generations if g.get('selected', False)]
        
        # Fallback: if no parents are marked as selected, use all parents
        if not selected_parents:
            selected_parents = prev_generations
        
        if not selected_parents:
            return None
        
        # Sort parents by beam_rank to ensure consistent ordering
        selected_parents.sort(key=lambda x: x.get('beam_rank', 0))
        
        # METHOD 1: Try to match prompt content to parent code
        if prompt and prompt != '[No prompt found]':
            # Look for parent code in the prompt
            # The prompt typically contains the parent's code that's being edited
            best_match = None
            best_match_score = 0
            
            # Debug: Extract function signatures/names from prompt for better matching
            prompt_functions = self._extract_function_signatures(prompt)
            
            if cfg.debug:
                print(f"            🔍 Analyzing prompt for parent matching:")
                print(f"               Available parents: {[p['id'] for p in selected_parents]}")
                print(f"               Prompt functions found: {prompt_functions}")
                for p in selected_parents:
                    preview = p.get('code', '')[:100].replace('\n', '\\n') if p.get('code') else '[No code]'
                    print(f"               {p['id']} code preview: {preview}...")
            
            for i, parent in enumerate(selected_parents):
                parent_code = parent.get('code', '')
                if parent_code and len(parent_code) > 10:  # Only consider substantial code
                    # Extract function signatures from parent code
                    parent_functions = self._extract_function_signatures(parent_code)
                    
                    # Try function signature matching first
                    function_match_score = self._calculate_function_signature_match(prompt_functions, parent_functions)
                    
                    if function_match_score > 0.8:  # High confidence function match
                        if cfg.debug:
                            print(f"               🎯 Function signature match: {parent['id']} (score: {function_match_score:.3f})")
                        return parent['id']
                    
                    # Fallback to text similarity matching
                    normalized_parent = ''.join(parent_code.split()).lower()
                    normalized_prompt = ''.join(prompt.split()).lower()
                    
                    if normalized_parent in normalized_prompt:
                        # Perfect match - parent code is in the prompt
                        if cfg.debug:
                            print(f"               ✅ Perfect text match: {parent['id']}")
                        return parent['id']
                    
                    # Partial matching - count common characters
                    common_chars = sum(1 for a, b in zip(normalized_parent, normalized_prompt) if a == b)
                    match_score = common_chars / max(len(normalized_parent), 1)
                    
                    if cfg.debug:
                        print(f"               📊 {parent['id']}: text_score={match_score:.3f}, func_score={function_match_score:.3f}")
                    
                    # Combine function and text scores
                    combined_score = max(function_match_score, match_score)
                    
                    if combined_score > best_match_score and combined_score > 0.3:  # At least 30% similarity
                        best_match = parent['id']
                        best_match_score = combined_score
            
            if best_match:
                if cfg.debug:
                    print(f"               🏆 Best match: {best_match} (score: {best_match_score:.3f})")
                return best_match
            elif cfg.debug:
                print(f"               ❌ No good matches found, falling back to beam expansion")
        
        # METHOD 2: Fall back to beam expansion logic if prompt matching fails
        num_parents = len(selected_parents)
        
        if num_parents == 0:
            return None
            
        # Use actual total_children instead of cfg.search_breadth for more accuracy
        children_per_parent = max(1, total_children // num_parents)
        
        # Map child index to parent index
        parent_idx = child_idx // children_per_parent
        
        # Handle edge cases where division doesn't distribute evenly
        parent_idx = min(parent_idx, num_parents - 1)
            
        # Debug logging for fallback logic
        if cfg.debug:
            print(f"            Fallback: child {child_idx} -> parent_idx {parent_idx} (children_per_parent={children_per_parent})")
        
        # Return the parent ID
        if 0 <= parent_idx < len(selected_parents):
            return selected_parents[parent_idx]['id']
        
        # Fallback: use first parent
        return selected_parents[0]['id']
    
    def _extract_function_signatures(self, code: str) -> List[str]:
        """Extract function signatures from C code for better matching"""
        import re
        
        # More comprehensive pattern to match C function signatures
        # Matches: return_type function_name(parameters)
        function_pattern = r'(\b(?:void|int|float|double|char|long|short|unsigned)\s+\w+\s*\([^)]*\))'
        
        matches = re.findall(function_pattern, code, re.MULTILINE)
        signatures = []
        
        for match in matches:
            # Clean up the signature
            # Remove extra whitespace and normalize
            cleaned = re.sub(r'\s+', ' ', match.strip())
            signatures.append(cleaned.lower())
        
        # Also try to extract function names for simpler matching
        name_pattern = r'\b(?:void|int|float|double|char|long|short|unsigned)\s+(\w+)\s*\('
        names = re.findall(name_pattern, code, re.MULTILINE)
        
        return signatures
    
    def _find_parent_by_generation_code(self, parent_generation: str, prev_generations: List[Dict]) -> Optional[str]:
        """
        Find parent ID by matching the exact parent_generation code.
        This is much more reliable than prompt matching since we have the exact parent code.
        """
        if not parent_generation or not prev_generations:
            return None
        
        # Normalize the parent generation for comparison
        normalized_parent = ''.join(parent_generation.split()).lower()
        
        # Try exact and fuzzy matching
        best_match = None
        best_score = 0
        
        for parent in prev_generations:
            parent_code = parent.get('code', '')
            if parent_code:
                normalized_code = ''.join(parent_code.split()).lower()
                
                # Check for exact match first
                if normalized_parent == normalized_code:
                    return parent['id']
                
                # Check for substring match (parent_generation might be a subset of parent_code)
                if normalized_parent in normalized_code:
                    return parent['id']
                
                if normalized_code in normalized_parent:
                    return parent['id']
                
                # Fuzzy matching - calculate similarity score
                if len(normalized_parent) > 10 and len(normalized_code) > 10:
                    # Calculate character-level similarity
                    common_chars = sum(1 for a, b in zip(normalized_parent, normalized_code) if a == b)
                    max_len = max(len(normalized_parent), len(normalized_code))
                    similarity = common_chars / max_len
                    
                    if similarity > best_score and similarity > 0.8:  # High similarity threshold
                        best_match = parent['id']
                        best_score = similarity
        
        if best_match:
            return best_match
        
        # If no match found, this might be the first iteration where parent_generation
        # doesn't correspond to any prev_generation (it comes from initial results)
        return None
    
    def _calculate_function_signature_match(self, prompt_functions: List[str], parent_functions: List[str]) -> float:
        """Calculate similarity score between function signatures"""
        if not prompt_functions or not parent_functions:
            return 0.0
        
        best_score = 0.0
        
        for prompt_func in prompt_functions:
            for parent_func in parent_functions:
                # Simple similarity - could be improved with more sophisticated matching
                if prompt_func == parent_func:
                    return 1.0  # Perfect match
                
                # Calculate character-level similarity
                common_chars = sum(1 for a, b in zip(prompt_func, parent_func) if a == b)
                max_len = max(len(prompt_func), len(parent_func))
                if max_len > 0:
                    score = common_chars / max_len
                    best_score = max(best_score, score)
        
        return best_score
    
    def _extract_reward_metrics(self, result: Dict[str, Any], reference_func: str = None) -> Dict[str, Any]:
        """Extract clean metrics dict from result for reward calculation"""
        return {
            'io_correct': result.get('io_correct', False),
            'io_percentage': result.get('io_percentage', 0.0),
            'compilation_failed': result.get('compilation_failed', True),
            'run_failed': result.get('run_failed', True),
            'c_dist': result.get('c_dist', float('inf')),
            'asm_dist': result.get('asm_dist', float('inf')),
            # Add error information for visualization
            'compilation_errors': result.get('compilation_errors', 'None'),
            'runtime_errors': result.get('runtime_errors', 'None'),
            'reference_func': reference_func or '[Reference function not available]',
        }
    
    def _compute_reward(self, result: Dict[str, Any], cfg) -> float:
        """Compute reward using the same function as search"""
        try:
            from src.utils.reward_func import reward_func
            return reward_func(
                result, cfg.compilation_weight, cfg.io_percentage_weight, 
                cfg.io_correct_weight, cfg.asm_weight, cfg.c_weight, cfg.logspace
            )
        except Exception as e:
            # Fallback simple reward if the function fails
            if result.get('io_correct', False):
                return 1.0
            elif not result.get('compilation_failed', True):
                return 0.5
            else:
                return 0.0
    
    def _create_visualization(self, function_name: str, generations: List[Dict[str, Any]]):
        """Create HTML visualization for one function"""
        from src.visualization.search_viz import SearchTreeVisualizer
        
        viz = SearchTreeVisualizer(self.viz_dir)
        
        # Add all generations to visualizer
        for gen in generations:
            # Add trajectory success information to metrics for the visualizer
            enhanced_metrics = gen['result'].copy()
            enhanced_metrics['node_successful'] = gen.get('node_successful', False)
            enhanced_metrics['trajectory_successful'] = gen.get('trajectory_successful', False)
            enhanced_metrics['successful_iteration'] = gen.get('successful_iteration', None)
            
            viz.add_generation(
                iteration=gen['iteration'],
                parent_id=gen['parent_id'] or "",
                code=gen['code'],
                prompt=gen['prompt'],
                reward=gen['reward'],
                metrics=enhanced_metrics,
                beam_rank=gen['beam_rank'],
                selected=gen['selected']
            )
        
        # Save visualization
        html_path = os.path.join(self.viz_dir, f"{function_name}_search.html")
        viz.save_visualization(function_name, html_path)
        
        # Also save raw generation data as JSON for debugging
        json_path = os.path.join(self.viz_dir, f"{function_name}_generations.json")
        with open(json_path, 'w') as f:
            json.dump(generations, f, indent=2, default=str)
        
        return html_path

def create_fixed_tracker(cfg) -> Optional[FixedSimpleTracker]:
    """Create tracker if visualization is enabled"""
    if not getattr(cfg, 'enable_visualization', False):
        return None
    return FixedSimpleTracker(cfg.output_dir)

def track_completed_rows(tracker: Optional[FixedSimpleTracker], 
                        all_rows, cfg, logger):
    """
    Process all completed rows and create visualizations.
    
    This is called ONCE at the end, after all search is complete.
    """
    if not tracker:
        return
    
    logger.info("Generating visualizations from completed search results...")
    
    viz_count = 0
    for _, row in all_rows.iterrows():
        try:
            tracker.extract_and_visualize_row(row, cfg)
            viz_count += 1
        except Exception as e:
            function_name = row.get('fname', 'unknown')
            logger.warning(f"Failed to create visualization for {function_name}: {e}")
            if cfg.debug:
                import traceback
                logger.debug(f"Traceback: {traceback.format_exc()}")
    
    # Create index page
    _create_index_page(tracker.viz_dir, all_rows, logger)
    
    logger.info(f"Generated {viz_count} visualizations in {tracker.viz_dir}")
    logger.info("")
    logger.info("🚀 To view visualizations:")
    logger.info("   1. Run: python serve_visualizations.py")
    logger.info("   2. Open http://localhost:8000 in your browser")
    logger.info("")
    logger.info("💡 This avoids CORS issues when loading cached files")

def _create_index_page(viz_dir: str, all_rows, logger):
    """Create index.html listing all visualizations"""
    
    function_names = []
    function_stats = {}
    
    for _, row in all_rows.iterrows():
        fname = row.get('fname', 'unknown')
        if fname != 'unknown' and fname not in function_stats:
            function_names.append(fname)
            
            # Get stats about this function
            iterations = 0
            total_generations = 0
            successful = False
            
            # Count iterations and generations
            for i in range(1, 10):  # Check up to 10 iterations
                results_key = f"edit_results_{i}"
                if results_key in row:
                    iterations = i
                    results = row[results_key]
                    if isinstance(results, dict):
                        total_generations += len(results)
                    
                    # Check if this iteration was successful
                    success_key = f"edit_step_successful_{i}"
                    if row.get(success_key, False):
                        successful = True
            
            function_stats[fname] = {
                'iterations': iterations,
                'total_generations': total_generations,
                'successful': successful
            }
    
    index_html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Beam Search Visualizations</title>
    <style>
        body {{ font-family: Arial, sans-serif; max-width: 1000px; margin: 40px auto; padding: 20px; background: #f5f5f5; }}
        .container {{ background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; margin-bottom: 10px; }}
        .subtitle {{ color: #7f8c8d; margin-bottom: 30px; }}
        .stats {{ background: #e8f4fd; border-left: 4px solid #3498db; padding: 15px; margin-bottom: 30px; border-radius: 4px; }}
        .function-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 15px; }}
        .function-card {{ 
            background: #f8f9fa; 
            border-radius: 6px; 
            padding: 20px; 
            border-left: 4px solid #3498db;
            transition: transform 0.2s ease;
        }}
        .function-card.successful {{ border-left-color: #27ae60; }}
        .function-card:hover {{ transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
        .function-card a {{ 
            text-decoration: none; 
            color: #2c3e50; 
            font-weight: 600; 
            font-size: 16px;
            display: block;
            margin-bottom: 8px;
        }}
        .function-card a:hover {{ color: #3498db; }}
        .function-meta {{ font-size: 13px; color: #666; line-height: 1.4; }}
        .status {{ font-weight: 500; }}
        .status.success {{ color: #27ae60; }}
        .status.incomplete {{ color: #f39c12; }}
        .instructions {{ 
            background: #e8f4fd; 
            border-left: 4px solid #3498db; 
            padding: 20px; 
            margin: 30px 0; 
            border-radius: 4px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 Beam Search Visualizations</h1>
        <p class="subtitle">Interactive visualizations showing the iterative search process for each function</p>
        
        <div class="stats">
            <strong>Search Summary:</strong> {len(function_names)} functions processed with iterative beam search
        </div>
        
        <div class="function-grid">
"""
    
    for fname in function_names:
        stats = function_stats[fname]
        status_class = "success" if stats['successful'] else "incomplete"
        status_text = "✅ Successful" if stats['successful'] else "❌ Failed"
        card_class = "successful" if stats['successful'] else ""
        
        index_html += f"""
            <div class="function-card {card_class}">
                <a href="{fname}_search.html">{fname}</a>
                <div class="function-meta">
                    <div class="status {status_class}">{status_text}</div>
                    {stats['iterations']} iterations • {stats['total_generations']} total generations<br>
                    <a href="{fname}_generations.json" style="font-size: 12px; color: #3498db;">Raw data (JSON)</a>
                </div>
            </div>
"""
    
    index_html += """
        </div>
        
        <div class="instructions">
            <h3>🚀 Important: Use Local Server</h3>
            <p style="background: #fff3cd; padding: 15px; border-radius: 4px; border-left: 4px solid #f39c12; margin-bottom: 20px;">
                <strong>CORS Issue Fix:</strong> To view full code and prompts, you need to serve these files via HTTP:<br>
                1. Run: <code>python serve_visualizations.py</code><br>
                2. Open <code>http://localhost:8000</code> in your browser<br>
                <em>Direct file:// access won't load cached files due to browser security restrictions.</em>
            </p>
            
            <h3>How to Use the Visualizations</h3>
            <ul>
                <li><strong>Click any node</strong> to see code preview, prompt preview, and detailed metrics in the sidebar</li>
                <li><strong>Double-click any node</strong> to open full details modal with tabbed interface</li>
                <li><strong>Use the controls</strong> to filter successful paths and change color schemes by different metrics</li>
                <li><strong>Hover over nodes</strong> for quick metric tooltips</li>
                <li><strong>View raw data</strong> links provide complete JSON dumps of all generation data</li>
            </ul>
            
            <h3>Understanding the Tree</h3>
            <ul>
                <li><strong>Node size</strong> indicates beam rank (larger = higher ranked in beam)</li>
                <li><strong>Node color</strong> shows performance (green = good, red = poor, based on selected metric)</li>
                <li><strong>Gold borders</strong> indicate successful generations (io_correct = true)</li>
                <li><strong>Lines</strong> show parent→child relationships in the search tree</li>
            </ul>
        </div>
    </div>
</body>
</html>"""
    
    index_path = os.path.join(viz_dir, "index.html")
    with open(index_path, 'w') as f:
        f.write(index_html)
    
    logger.info(f"Created index page: {index_path}")

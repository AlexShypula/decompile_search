#!/usr/bin/env python3
"""
Search Tracker for Generation Node Management
Clean integration module for tracking beam search generations.
"""

import os
import json
import hashlib
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from .search_viz import SearchTreeVisualizer

@dataclass
class GenerationNode:
    """Represents a single generation in the beam search tree"""
    id: str
    parent_id: Optional[str]
    function_name: str
    iteration: int
    beam_rank: int
    
    # Content
    code: str
    prompt: str
    
    # Evaluation results
    reward: float
    metrics: Dict[str, Any]
    success: bool
    
    # Metadata
    selected_for_expansion: bool
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

class SearchTracker:
    """
    Tracks beam search generations and creates visualizations.
    
    This class provides a clean interface to integrate with search.py
    without disrupting the existing logic.
    """
    
    def __init__(self, output_dir: str, enable_visualization: bool = True):
        self.output_dir = output_dir
        self.enable_visualization = enable_visualization
        
        # Storage
        self.generations: Dict[str, List[GenerationNode]] = {}  # function_name -> [nodes]
        self.visualizers: Dict[str, SearchTreeVisualizer] = {}  # function_name -> visualizer
        
        # Setup directories
        if self.enable_visualization:
            self.viz_dir = os.path.join(output_dir, "visualizations")
            os.makedirs(self.viz_dir, exist_ok=True)
    
    def track_initial_generation(self, function_name: str, code: str, 
                               result: Dict[str, Any], reward: float) -> str:
        """
        Track the initial generation (iteration 0).
        
        Args:
            function_name: Name of the function being optimized
            code: Initial code/generation
            result: Evaluation result dictionary
            reward: Computed reward score
            
        Returns:
            generation_id: Unique ID for this generation
        """
        gen_id = f"{function_name}_iter0_rank0"
        
        node = GenerationNode(
            id=gen_id,
            parent_id=None,
            function_name=function_name,
            iteration=0,
            beam_rank=0,
            code=code,
            prompt="[Initial generation - no prompt]",
            reward=reward,
            metrics=result,
            success=result.get('io_correct', False),
            selected_for_expansion=True,  # Root is always expanded
            timestamp=self._get_timestamp()
        )
        
        # Store generation
        if function_name not in self.generations:
            self.generations[function_name] = []
        self.generations[function_name].append(node)
        
        # Add to visualizer
        if self.enable_visualization:
            viz = self._get_visualizer(function_name)
            viz.add_generation(
                iteration=0,
                parent_id="",
                code=code,
                prompt=node.prompt,
                reward=reward,
                metrics=result,
                beam_rank=0,
                selected=True
            )
        
        return gen_id
    
    def track_generation_batch(self, function_name: str, iteration: int,
                             parent_generations: List[Dict[str, Any]],
                             new_codes: List[str], new_prompts: List[str],
                             new_results: List[Dict[str, Any]], 
                             rewards: List[float],
                             selected_indices: List[int]) -> List[str]:
        """
        Track a batch of new generations from beam search expansion.
        
        Args:
            function_name: Name of function being optimized
            iteration: Current search iteration (1, 2, 3, ...)
            parent_generations: List of parent generation info
            new_codes: List of newly generated code
            new_prompts: List of prompts that generated the code
            new_results: List of evaluation results
            rewards: List of computed rewards
            selected_indices: Indices of generations selected for next iteration
            
        Returns:
            List of generation IDs for the new generations
        """
        new_gen_ids = []
        
        if function_name not in self.generations:
            self.generations[function_name] = []
        
        # Track each new generation
        for i, (code, prompt, result, reward) in enumerate(zip(new_codes, new_prompts, new_results, rewards)):
            # Determine parent
            parent_idx = self._get_parent_index(i, len(parent_generations), len(new_codes))
            parent_id = parent_generations[parent_idx]['id'] if parent_generations else None
            
            gen_id = f"{function_name}_iter{iteration}_rank{i}"
            
            node = GenerationNode(
                id=gen_id,
                parent_id=parent_id,
                function_name=function_name,
                iteration=iteration,
                beam_rank=i,
                code=code,
                prompt=prompt,
                reward=reward,
                metrics=result,
                success=result.get('io_correct', False),
                selected_for_expansion=i in selected_indices,
                timestamp=self._get_timestamp()
            )
            
            self.generations[function_name].append(node)
            new_gen_ids.append(gen_id)
            
            # Add to visualizer
            if self.enable_visualization:
                viz = self._get_visualizer(function_name)
                viz.add_generation(
                    iteration=iteration,
                    parent_id=parent_id or "",
                    code=code,
                    prompt=prompt,
                    reward=reward,
                    metrics=result,
                    beam_rank=i,
                    selected=i in selected_indices
                )
        
        return new_gen_ids
    
    def get_selected_generations(self, function_name: str, iteration: int) -> List[Dict[str, Any]]:
        """
        Get the generations selected for expansion in the next iteration.
        
        Args:
            function_name: Name of function
            iteration: Current iteration
            
        Returns:
            List of generation info dicts for selected generations
        """
        if function_name not in self.generations:
            return []
        
        selected = []
        for node in self.generations[function_name]:
            if node.iteration == iteration and node.selected_for_expansion:
                selected.append({
                    'id': node.id,
                    'code': node.code,
                    'result': node.metrics,
                    'reward': node.reward
                })
        
        return selected
    
    def save_all_data(self):
        """Save generation data and create visualizations"""
        
        # Save raw generation data as JSON
        self._save_generation_data()
        
        # Create visualizations if enabled
        if self.enable_visualization:
            self._create_visualizations()
            self._create_index_page()
    
    def _get_visualizer(self, function_name: str) -> SearchTreeVisualizer:
        """Get or create visualizer for a function"""
        if function_name not in self.visualizers:
            self.visualizers[function_name] = SearchTreeVisualizer(self.viz_dir)
        return self.visualizers[function_name]
    
    def _get_parent_index(self, child_idx: int, num_parents: int, num_children: int) -> int:
        """
        Determine which parent generated this child based on beam expansion logic.
        
        This assumes that children are generated in groups, with each parent
        generating (num_children // num_parents) children.
        """
        children_per_parent = num_children // num_parents
        return min(child_idx // children_per_parent, num_parents - 1)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def _save_generation_data(self):
        """Save all generation data as JSON"""
        data_file = os.path.join(self.output_dir, "generation_data.json")
        
        # Convert to serializable format
        serializable_data = {}
        for func_name, nodes in self.generations.items():
            serializable_data[func_name] = [node.to_dict() for node in nodes]
        
        with open(data_file, 'w') as f:
            json.dump(serializable_data, f, indent=2, default=str)
        
        print(f"Saved generation data: {data_file}")
    
    def _create_visualizations(self):
        """Create HTML visualizations for all functions"""
        for function_name, viz in self.visualizers.items():
            html_path = os.path.join(self.viz_dir, f"{function_name}_search.html")
            viz.save_visualization(function_name, html_path)
            print(f"Saved visualization: {html_path}")
    
    def _create_index_page(self):
        """Create an index page listing all visualizations"""
        index_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Beam Search Visualizations</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
        .function-list { list-style: none; padding: 0; }
        .function-item { margin: 15px 0; padding: 15px; background: #f8f9fa; border-radius: 8px; border-left: 4px solid #3498db; }
        .function-item a { text-decoration: none; color: #2c3e50; font-weight: 500; font-size: 16px; }
        .function-item a:hover { color: #3498db; }
        .stats { font-size: 14px; color: #666; margin-top: 5px; }
    </style>
</head>
<body>
    <h1>🔍 Beam Search Visualizations</h1>
    <p>Interactive visualizations showing the beam search process for each function.</p>
    
    <ul class="function-list">
"""
        
        for func_name in self.visualizers.keys():
            num_generations = len(self.generations.get(func_name, []))
            max_iteration = max((node.iteration for node in self.generations.get(func_name, [])), default=0)
            
            index_html += f"""
        <li class="function-item">
            <a href="{func_name}_search.html">{func_name}</a>
            <div class="stats">{num_generations} generations across {max_iteration + 1} iterations</div>
        </li>
"""
        
        index_html += """
    </ul>
    
    <h2>How to Use</h2>
    <ul>
        <li><strong>Click nodes</strong> to see code/prompt previews and metrics</li>
        <li><strong>Double-click nodes</strong> for detailed modal with full content</li>
        <li><strong>Use controls</strong> to filter and change color schemes</li>
        <li><strong>Hover nodes</strong> for quick metric tooltips</li>
    </ul>
</body>
</html>"""
        
        index_path = os.path.join(self.viz_dir, "index.html")
        with open(index_path, 'w') as f:
            f.write(index_html)
        
        print(f"Created index page: {index_path}")

# Integration helper functions for search.py
def create_tracker_from_config(cfg) -> Optional[SearchTracker]:
    """Create SearchTracker from search config, if visualization is enabled"""
    if not getattr(cfg, 'enable_visualization', False):
        return None
    
    return SearchTracker(
        output_dir=cfg.output_dir,
        enable_visualization=True
    )

def track_initial_generations(tracker: Optional[SearchTracker], 
                            decompiled_results, cfg) -> Dict[str, str]:
    """
    Track initial generations from decompiled results.
    
    Returns:
        Dict mapping function_name -> initial_generation_id
    """
    if tracker is None:
        return {}
    
    initial_gen_ids = {}
    
    for _, row in decompiled_results.iterrows():
        function_name = row.get('fname', 'unknown')
        
        # Get initial generation and result
        if cfg.decompile:
            # If we just ran decompilation
            initial_code = row.get('extracted_functions', [''])[0]
            initial_result = row.get('results', {})
        else:
            # If using pre-existing results
            initial_code = row.get(cfg.edit_input_column, [''])[0]
            initial_result = row.get(cfg.results_column_name, [{}])[0]
        
        # Compute reward
        from src.utils.reward_func import reward_func
        reward = reward_func(
            initial_result, cfg.compilation_weight, cfg.asm_weight,
            cfg.learned_c_weight, cfg.io_percentage_weight,
            cfg.io_correct_weight, cfg.c_weight, cfg.logspace
        )
        
        # Track initial generation
        gen_id = tracker.track_initial_generation(
            function_name=function_name,
            code=initial_code,
            result=initial_result,
            reward=reward
        )
        
        initial_gen_ids[function_name] = gen_id
    
    return initial_gen_ids

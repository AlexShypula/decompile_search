#!/usr/bin/env python3
"""
Beam Search Visualization Generator
Creates interactive HTML visualization focusing on metrics, not raw code.
"""

import json
import os
from typing import Dict, List, Any
from dataclasses import dataclass, asdict
import html
import hashlib

@dataclass
class GenerationNode:
    id: str
    parent_id: str
    iteration: int
    code_hash: str  # Hash instead of full code for compact storage
    code_preview: str  # First few lines only
    prompt_hash: str  # Hash for the prompt that generated this code
    prompt_preview: str  # First few lines of the prompt
    reward: float
    metrics: Dict[str, Any]  # asm_dist, io_percentage, c_dist, etc.
    beam_rank: int
    selected: bool
    success: bool

class SearchTreeVisualizer:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.nodes = []
        self.function_name = ""
        
    def add_generation(self, iteration: int, parent_id: str, code: str, prompt: str,
                      reward: float, metrics: dict, beam_rank: int, selected: bool):
        """Add a generation to the visualization"""
        # Create compact representation
        code_hash = hashlib.md5(code.encode()).hexdigest()[:8]
        code_preview = self._create_code_preview(code)
        
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()[:8]
        prompt_preview = self._create_prompt_preview(prompt)
        
        # Use trajectory success if available, otherwise fall back to individual io_correct
        success = metrics.get('node_successful', metrics.get('io_correct', False))
        
        node = GenerationNode(
            id=f"gen_{iteration}_{beam_rank}",
            parent_id=parent_id,
            iteration=iteration,
            code_hash=code_hash,
            code_preview=code_preview,
            prompt_hash=prompt_hash,
            prompt_preview=prompt_preview,
            reward=reward,
            metrics=metrics,
            beam_rank=beam_rank,
            selected=selected,
            success=success
        )
        self.nodes.append(node)
        
        # Store full code separately for on-demand loading
        code_file = os.path.join(self.output_dir, "code_cache", f"{code_hash}.c")
        os.makedirs(os.path.dirname(code_file), exist_ok=True)
        with open(code_file, 'w') as f:
            f.write(code)
            
        # Store full prompt separately for on-demand loading
        prompt_file = os.path.join(self.output_dir, "prompt_cache", f"{prompt_hash}.txt")
        os.makedirs(os.path.dirname(prompt_file), exist_ok=True)
        with open(prompt_file, 'w') as f:
            f.write(prompt)
    
    def _create_code_preview(self, code: str, max_lines: int = 3) -> str:
        """Create a short preview of the code"""
        lines = code.strip().split('\n')
        if len(lines) <= max_lines:
            return code
        
        preview_lines = lines[:max_lines]
        return '\n'.join(preview_lines) + f'\n... ({len(lines) - max_lines} more lines)'
    
    def _create_prompt_preview(self, prompt: str, max_chars: int = 150) -> str:
        """Create a short preview of the prompt"""
        if len(prompt) <= max_chars:
            return prompt
        
        # Try to break at a reasonable point (end of sentence or line)
        truncated = prompt[:max_chars]
        for break_char in ['\n', '. ', '? ', '! ']:
            if break_char in truncated:
                break_point = truncated.rfind(break_char) + len(break_char) - 1
                if break_point > max_chars * 0.7:  # Don't break too early
                    return prompt[:break_point] + f"... ({len(prompt) - break_point} more chars)"
        
        return truncated + f"... ({len(prompt) - max_chars} more chars)"
    
    def generate_html(self, function_name: str) -> str:
        """Generate interactive HTML visualization"""
        self.function_name = function_name
        
        # Convert nodes to JSON for JavaScript
        nodes_json = json.dumps([asdict(node) for node in self.nodes], indent=2)
        
        html_template = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Beam Search: {function_name}</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        {self._get_css()}
    </style>
</head>
<body>
    <div id="header">
        <h1>Beam Search Visualization: {function_name}</h1>
        <div id="controls">
            <label>
                <input type="checkbox" id="showOnlySuccess" /> Show only successful paths
            </label>
            <label>
                Color by: 
                <select id="colorMetric">
                    <option value="reward">Overall Reward</option>
                    <option value="asm_dist">ASM Distance</option>
                    <option value="io_percentage">I/O Percentage</option>
                    <option value="c_dist">C Distance</option>
                </select>
            </label>
            <button id="animateSearch">Animate Search</button>
        </div>
    </div>
    
    <div id="main-content">
        <div id="tree-container">
            <svg id="search-tree"></svg>
        </div>
        
        <div id="sidebar">
            <div id="node-details">
                <h3>Select a node to view details</h3>
                <p>Click on any node in the tree to see its code, prompt, and metrics.</p>
            </div>
            
            <div id="metrics-table">
                <h3>Search Progress</h3>
                <table id="progress-table">
                    <thead>
                        <tr>
                            <th>Iteration</th>
                            <th>Best Reward</th>
                            <th>Best ASM Dist</th>
                            <th>Best I/O %</th>
                            <th>Best C Dist</th>
                        </tr>
                    </thead>
                    <tbody></tbody>
                </table>
            </div>
        </div>
    </div>
    
    <div id="code-modal" class="modal">
        <div class="modal-content">
            <span class="close">&times;</span>
            <h3 id="modal-title">Generation Details</h3>
            
            <div id="modal-tabs">
                <button class="tab-button active" onclick="showTab('prompt-tab')">Prompt</button>
                <button class="tab-button" onclick="showTab('code-tab')">Generated Code</button>
                <button class="tab-button" onclick="showTab('comparison-tab')">Code Comparison</button>
            </div>
            
            <div id="prompt-tab" class="tab-content active">
                <h4>Input Prompt</h4>
                <div class="prompt-info">
                    <p><strong>Prompt Type:</strong> <span id="prompt-type">edit_with_ghidra</span></p>
                    <p><strong>Parent Generation:</strong> <span id="parent-gen">gen_0_0</span></p>
                </div>
                <pre id="full-prompt"></pre>
            </div>
            
            <div id="code-tab" class="tab-content">
                <h4>Generated Code</h4>
                <div class="code-info">
                    <p><strong>Reward:</strong> <span id="code-reward">0.750</span></p>
                    <p><strong>Success:</strong> <span id="code-success">✅ I/O Correct</span></p>
                    <p><strong>Compilation Errors:</strong> <span id="compilation-errors">None</span></p>
                    <p><strong>Runtime Errors:</strong> <span id="runtime-errors">None</span></p>
                </div>
                <pre id="full-code"></pre>
            </div>
            
            <div id="comparison-tab" class="tab-content">
                <h4>Code Evolution</h4>
                <div id="code-diff-container">
                    <div class="code-section">
                        <h5>Reference Function</h5>
                        <pre id="reference-code"></pre>
                    </div>
                    <div class="code-section">
                        <h5>Ghidra Decompiled</h5>
                        <pre id="ghidra-code"></pre>
                    </div>
                    <div class="code-section">
                        <h5>Parent Code</h5>
                        <pre id="parent-code"></pre>
                    </div>
                    <div class="code-section">
                        <h5>Current Code</h5>
                        <pre id="current-code"></pre>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const nodes = {nodes_json};
        {self._get_javascript()}
    </script>
</body>
</html>"""
        
        return html_template
    
    def _get_css(self) -> str:
        return """
        body { 
            font-family: Arial, sans-serif; 
            margin: 0; 
            padding: 0;
            background-color: #f5f5f5;
        }
        
        #header {
            background: #2c3e50;
            color: white;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        #header h1 {
            margin: 0 0 15px 0;
            font-size: 24px;
        }
        
        #controls {
            display: flex;
            gap: 20px;
            align-items: center;
        }
        
        #controls label {
            font-size: 14px;
        }
        
        #controls input, #controls select, #controls button {
            margin-left: 8px;
            padding: 4px 8px;
        }
        
        #main-content {
            display: flex;
            height: calc(100vh - 120px);
        }
        
        #tree-container {
            flex: 1;
            background: white;
            margin: 10px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        #sidebar {
            width: 350px;
            background: white;
            margin: 10px 10px 10px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            padding: 20px;
            overflow-y: auto;
        }
        
        .node {
            cursor: pointer;
            transition: all 0.3s ease;
        }
        
        .node:hover {
            stroke-width: 3px;
            stroke: #3498db;
        }
        
        .node.success {
            stroke: #27ae60;
            stroke-width: 3px;
        }
        
        .node.selected-node {
            stroke: #e74c3c;
            stroke-width: 4px;
        }
        
        .link {
            fill: none;
            stroke: #bdc3c7;
            stroke-width: 2;
        }
        
        .node-label {
            font-size: 10px;
            text-anchor: middle;
            pointer-events: none;
        }
        
        #progress-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }
        
        #progress-table th, #progress-table td {
            padding: 8px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        
        #progress-table th {
            background-color: #f8f9fa;
            font-weight: bold;
        }
        
        .modal {
            display: none;
            position: fixed;
            z-index: 1000;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0,0,0,0.5);
        }
        
        .modal-content {
            background-color: white;
            margin: 3% auto;
            padding: 20px;
            border-radius: 8px;
            width: 90%;
            max-width: 1400px;
            max-height: 85vh;
            overflow-y: auto;
        }
        
        #modal-tabs {
            display: flex;
            border-bottom: 2px solid #ddd;
            margin-bottom: 20px;
        }
        
        .tab-button {
            background: none;
            border: none;
            padding: 12px 20px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            border-bottom: 3px solid transparent;
            transition: all 0.3s ease;
        }
        
        .tab-button:hover {
            background-color: #f8f9fa;
        }
        
        .tab-button.active {
            border-bottom-color: #3498db;
            color: #3498db;
        }
        
        .tab-content {
            display: none;
        }
        
        .tab-content.active {
            display: block;
        }
        
        .prompt-info, .code-info {
            background: #f8f9fa;
            padding: 10px 15px;
            border-radius: 4px;
            margin-bottom: 15px;
            border-left: 4px solid #3498db;
        }
        
        .prompt-info p, .code-info p {
            margin: 5px 0;
        }
        
        .close {
            color: #aaa;
            float: right;
            font-size: 28px;
            font-weight: bold;
            cursor: pointer;
        }
        
        .close:hover {
            color: #000;
        }
        
        #code-diff-container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin-top: 20px;
        }
        
        .code-section {
            min-width: 0; /* Allow grid items to shrink */
        }
        
        .code-section pre {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 4px;
            font-size: 12px;
            line-height: 1.4;
            overflow-x: auto;
            max-height: 400px;
            overflow-y: auto;
        }
        
        .metric-badge {
            display: inline-block;
            padding: 2px 6px;
            border-radius: 3px;
            font-size: 11px;
            margin: 2px;
        }
        
        .metric-good { background: #d4edda; color: #155724; }
        .metric-medium { background: #fff3cd; color: #856404; }
        .metric-bad { background: #f8d7da; color: #721c24; }
        """
    
    def _get_javascript(self) -> str:
        return """
        // Global variables
        let svg, g, simulation;
        let currentColorMetric = 'reward';
        let showOnlySuccess = false;
        let selectedNode = null;
        
        // Initialize visualization
        document.addEventListener('DOMContentLoaded', function() {
            console.log('DOM loaded, initializing visualization');
            console.log('Number of nodes:', nodes.length);
            
            // Initialize sidebar with default content
            const sidebar = document.getElementById('node-details');
            if (sidebar) {
                sidebar.innerHTML = `
                    <h3>Select a node to view details</h3>
                    <p>Click on any node in the tree to see its code, prompt, and metrics.</p>
                `;
            }
            
            initializeVisualization();
            setupEventListeners();
            updateProgressTable();
        });
        
        function initializeVisualization() {
            const container = d3.select("#tree-container");
            const containerRect = container.node().getBoundingClientRect();
            
            svg = d3.select("#search-tree")
                .attr("width", containerRect.width)
                .attr("height", containerRect.height);
            
            g = svg.append("g");
            
            // Add zoom behavior
            const zoom = d3.zoom()
                .scaleExtent([0.1, 4])
                .on("zoom", (event) => {
                    g.attr("transform", event.transform);
                });
            
            svg.call(zoom);
            
            drawTree();
        }
        
        function drawTree() {
            const filteredNodes = showOnlySuccess ? 
                nodes.filter(n => n.success || hasSuccessfulDescendant(n)) : 
                nodes;
            
            // Create hierarchical layout
            const root = d3.stratify()
                .id(d => d.id)
                .parentId(d => d.parent_id || null)
                (filteredNodes);
            
            const treeLayout = d3.tree()
                .size([600, 800])
                .separation((a, b) => a.parent == b.parent ? 1 : 2);
            
            treeLayout(root);
            
            // Clear previous elements
            g.selectAll("*").remove();
            
            // Draw links
            const links = g.selectAll(".link")
                .data(root.links())
                .enter().append("path")
                .attr("class", "link")
                .attr("d", d3.linkVertical()
                    .x(d => d.x)
                    .y(d => d.y));
            
            // Draw nodes
            const nodeGroups = g.selectAll(".node-group")
                .data(root.descendants())
                .enter().append("g")
                .attr("class", "node-group")
                .attr("transform", d => `translate(${d.x},${d.y})`);
            
            const nodeCircles = nodeGroups.append("circle")
                .attr("class", "node")
                .attr("r", d => Math.max(6, 8 + d.data.reward * 12))  // Size based on reward (6-20px range)
                .attr("fill", d => getNodeColor(d.data))
                .classed("success", d => d.data.success)
                .on("click", handleNodeClick)
                .on("mouseover", handleNodeHover);
            
            // Add node labels
            nodeGroups.append("text")
                .attr("class", "node-label")
                .attr("dy", "0.3em")
                .text(d => d.data.id.split('_')[2] || '0');
            
            // Add iteration labels
            nodeGroups.append("text")
                .attr("class", "iteration-label")
                .attr("dy", "-15px")
                .attr("text-anchor", "middle")
                .style("font-size", "8px")
                .style("fill", "#666")
                .text(d => `I${d.data.iteration}`);
        }
        
        function getNodeColor(nodeData) {
            const metric = nodeData.metrics[currentColorMetric] || nodeData[currentColorMetric] || 0;
            
            // Color scale based on metric
            const colorScale = d3.scaleSequential(d3.interpolateRdYlGn);
            
            if (currentColorMetric === 'asm_dist' || currentColorMetric === 'c_dist') {
                // Lower is better for distances
                return colorScale(1 - Math.min(metric, 1));
            } else {
                // Higher is better for percentages and rewards
                return colorScale(Math.min(metric, 1));
            }
        }
        
        function handleNodeClick(event, d) {
            console.log('Node clicked:', d.data.id, d.data);
            
            try {
                selectedNode = d.data;
                
                // Update visual selection
                d3.selectAll(".node").classed("selected-node", false);
                d3.select(event.target).classed("selected-node", true);
                
                // Update sidebar
                updateNodeDetails(d.data);
                
                // Show code modal if double-clicked
                if (event.detail === 2) {
                    console.log('Double-click detected, opening modal');
                    showCodeModal(d.data);
                }
            } catch (error) {
                console.error('Error in handleNodeClick:', error);
                alert('Error clicking node. Check console for details.');
            }
        }
        
        function handleNodeHover(event, d) {
            // Show tooltip with key metrics
            const tooltip = d3.select("body").append("div")
                .attr("class", "tooltip")
                .style("position", "absolute")
                .style("background", "rgba(0,0,0,0.8)")
                .style("color", "white")
                .style("padding", "8px")
                .style("border-radius", "4px")
                .style("font-size", "12px")
                .style("pointer-events", "none")
                .html(`
                    <strong>${d.data.id}</strong><br/>
                    Reward: ${d.data.reward.toFixed(3)}<br/>
                    ASM Dist: ${(d.data.metrics.asm_dist || 0).toFixed(3)}<br/>
                    I/O: ${((d.data.metrics.io_percentage || 0)).toFixed(3)}<br/>
                    ${d.data.metrics.io_correct ? '✅ I/O SUCCESS' : ''}
                `);
            
            // Position tooltip
            tooltip.style("left", (event.pageX + 10) + "px")
                   .style("top", (event.pageY - 10) + "px");
            
            // Remove tooltip on mouse leave
            d3.select(event.target).on("mouseleave", () => {
                tooltip.remove();
            });
        }
        
        function updateNodeDetails(nodeData) {
            console.log('Updating node details for:', nodeData.id);
            console.log('Node data:', nodeData);
            
            try {
                const detailsDiv = d3.select("#node-details");
                console.log('Details div found:', detailsDiv.node());
                
                if (!detailsDiv.node()) {
                    console.error('Could not find #node-details element');
                    return;
                }
                
                const metricsHtml = Object.entries(nodeData.metrics || {})
                    .filter(([key, value]) => !['compilation_errors', 'runtime_errors', 'reference_func'].includes(key))
                    .map(([key, value]) => {
                        const badgeClass = getMetricBadgeClass(key, value);
                        let displayValue;
                        if (typeof value === 'number') {
                            displayValue = value.toFixed(3);
                        } else if (value === null || value === undefined) {
                            displayValue = 'N/A';
                        } else {
                            displayValue = String(value);
                        }
                        return `<span class="metric-badge ${badgeClass}">${key}: ${displayValue}</span>`;
                    })
                    .join('');
                
                console.log('Generated metrics HTML:', metricsHtml);
            
            detailsDiv.html(`
                <h3>${nodeData.id || 'Unknown Node'}</h3>
                <p><strong>Iteration:</strong> ${nodeData.iteration || 0}</p>
                <p><strong>Reward:</strong> ${typeof nodeData.reward === 'number' ? nodeData.reward.toFixed(3) : 'N/A'}</p>
                <p><strong>Beam Rank:</strong> ${nodeData.beam_rank || 0}</p>
                <p><strong>Status:</strong> ${nodeData.success ? '✅ Success' : '❌ Failed'}</p>
                
                <h4>Metrics:</h4>
                <div class="metrics-container">
                    ${metricsHtml}
                </div>
                
                <h4>Code Preview:</h4>
                <pre style="background: #f8f9fa; padding: 10px; border-radius: 4px; font-size: 11px;">
${nodeData.code_preview || '[No code preview available]'}</pre>
                
                <h4>Prompt Preview:</h4>
                <pre style="background: #fff3cd; padding: 10px; border-radius: 4px; font-size: 10px; max-height: 80px; overflow-y: auto;">
${nodeData.prompt_preview || '[No prompt preview available]'}</pre>
                
                <button onclick="showCodeModal(selectedNode)" style="margin-top: 10px; padding: 8px 16px; background: #3498db; color: white; border: none; border-radius: 4px; cursor: pointer;">
                    View Full Details
                </button>
            `);
            } catch (error) {
                console.error('Error updating node details:', error);
                const detailsDiv = d3.select("#node-details");
                detailsDiv.html(`
                    <h3>Error Loading Details</h3>
                    <p>There was an error loading the node details. Check the console for more information.</p>
                    <button onclick="location.reload()" style="margin-top: 10px; padding: 8px 16px; background: #e74c3c; color: white; border: none; border-radius: 4px; cursor: pointer;">
                        Reload Page
                    </button>
                `);
            }
        }
        
        function getMetricBadgeClass(key, value) {
            if (typeof value !== 'number') return 'metric-medium';
            
            // Define good/bad thresholds for different metrics
            const thresholds = {
                'asm_dist': { good: 0.1, bad: 0.3 },
                'c_dist': { good: 0.1, bad: 0.3 },
                'io_percentage': { good: 0.9, bad: 0.6 },
                'reward': { good: 0.7, bad: 0.4 }
            };
            
            const threshold = thresholds[key];
            if (!threshold) return 'metric-medium';
            
            if (key.includes('dist')) {
                // Lower is better for distances
                return value <= threshold.good ? 'metric-good' : 
                       value <= threshold.bad ? 'metric-medium' : 'metric-bad';
            } else {
                // Higher is better for percentages/rewards
                return value >= threshold.good ? 'metric-good' : 
                       value >= threshold.bad ? 'metric-medium' : 'metric-bad';
            }
        }
        
        async function showCodeModal(nodeData) {
            // Update modal title
            document.getElementById('modal-title').textContent = 
                `Generation Details: ${nodeData.id}`;
            
            // Update prompt tab
            document.getElementById('prompt-type').textContent = 
                'edit_with_ghidra'; // This would come from config
            document.getElementById('parent-gen').textContent = 
                nodeData.parent_id || 'Root';
            
            // Load full prompt
            try {
                const promptResponse = await fetch(`prompt_cache/${nodeData.prompt_hash}.txt`);
                const fullPrompt = promptResponse.ok ? await promptResponse.text() : 
                    nodeData.prompt_preview + "\\n\\n[Could not load full prompt - see instructions below]";
                document.getElementById('full-prompt').textContent = fullPrompt;
            } catch (e) {
                document.getElementById('full-prompt').textContent = 
                    nodeData.prompt_preview + "\\n\\n[CORS Error: Please use the local server to view full content]\\n\\n" +
                    "To fix this issue:\\n" +
                    "1. Run: python serve_visualizations.py\\n" +
                    "2. Open the visualization in the browser via http://localhost:8000\\n" +
                    "3. This allows loading of cached code and prompt files";
            }
            
            // Update code tab
            document.getElementById('code-reward').textContent = 
                nodeData.reward.toFixed(3);
            document.getElementById('code-success').textContent = 
                nodeData.success ? '✅ I/O Correct' : '❌ Failed';
            
            // Display compilation and runtime errors (truncate if too long)
            const compilationErrors = nodeData.metrics.compilation_errors || 'None';
            const runtimeErrors = nodeData.metrics.runtime_errors || 'None';
            
            const formatError = (error) => {
                if (!error || error === 'None' || error === null) return 'None';
                const errorStr = Array.isArray(error) ? error.join('; ') : error.toString();
                return errorStr.length > 200 ? errorStr.substring(0, 200) + '...' : errorStr;
            };
            
            document.getElementById('compilation-errors').textContent = formatError(compilationErrors);
            document.getElementById('runtime-errors').textContent = formatError(runtimeErrors);
            
            // Load full code
            try {
                const codeResponse = await fetch(`code_cache/${nodeData.code_hash}.c`);
                const fullCode = codeResponse.ok ? await codeResponse.text() : 
                    nodeData.code_preview + "\\n\\n[Could not load full code - see instructions below]";
                document.getElementById('full-code').textContent = fullCode;
                document.getElementById('current-code').textContent = fullCode;
            } catch (e) {
                const fallbackCode = nodeData.code_preview + "\\n\\n[CORS Error: Please use the local server to view full content]\\n\\n" +
                    "To fix this issue:\\n" +
                    "1. Run: python serve_visualizations.py\\n" +
                    "2. Open the visualization in the browser via http://localhost:8000\\n" +
                    "3. This allows loading of cached code and prompt files";
                document.getElementById('full-code').textContent = fallbackCode;
                document.getElementById('current-code').textContent = fallbackCode;
            }
            
            // Update comparison tab - parent code
            const parentNode = nodes.find(n => n.id === nodeData.parent_id);
            if (parentNode) {
                try {
                    const parentCodeResponse = await fetch(`code_cache/${parentNode.code_hash}.c`);
                    const parentFullCode = parentCodeResponse.ok ? await parentCodeResponse.text() : 
                        parentNode.code_preview + "\\n\\n[Could not load parent code - see instructions below]";
                    document.getElementById('parent-code').textContent = parentFullCode;
                } catch (e) {
                    document.getElementById('parent-code').textContent = 
                        parentNode.code_preview + "\\n\\n[CORS Error: Please use the local server to view full content]\\n\\n" +
                        "Run: python serve_visualizations.py";
                }
            } else {
                document.getElementById('parent-code').textContent = 
                    "[No parent - this is the root generation]";
            }
            
            // Add reference function (from the original row data)
            const referenceCode = nodeData.metrics.reference_func || '[Reference function not available]';
            document.getElementById('reference-code').textContent = referenceCode;
            
            // Add Ghidra decompiled code (from the generation data)
            const ghidraCode = nodeData.metrics.ghidra_input || '[Ghidra decompiled code not available]';
            document.getElementById('ghidra-code').textContent = ghidraCode;
            
            // Show modal with first tab active
            showTab('prompt-tab');
            document.getElementById('code-modal').style.display = 'block';
        }
        
        function showTab(tabId) {
            // Hide all tabs
            const tabs = document.querySelectorAll('.tab-content');
            tabs.forEach(tab => tab.classList.remove('active'));
            
            const buttons = document.querySelectorAll('.tab-button');
            buttons.forEach(btn => btn.classList.remove('active'));
            
            // Show selected tab
            document.getElementById(tabId).classList.add('active');
            
            // Activate corresponding button
            const tabButtons = {
                'prompt-tab': 0,
                'code-tab': 1,
                'comparison-tab': 2
            };
            buttons[tabButtons[tabId]].classList.add('active');
        }
        
        function updateProgressTable() {
            const iterationStats = {};
            
            // Group nodes by iteration
            nodes.forEach(node => {
                if (!iterationStats[node.iteration]) {
                    iterationStats[node.iteration] = {
                        rewards: [],
                        asmDists: [],
                        ioPercentages: [],
                        cDists: []
                    };
                }
                
                const stats = iterationStats[node.iteration];
                stats.rewards.push(node.reward || 0);
                
                // Handle ASM distance - use Infinity for missing values so Math.min works correctly
                const asmDist = node.metrics.asm_dist;
                stats.asmDists.push(asmDist !== undefined && asmDist !== null && !isNaN(asmDist) ? asmDist : Infinity);
                
                // Handle I/O percentage - should be between 0 and 1, not 0 and 100
                const ioPercentage = node.metrics.io_percentage;
                stats.ioPercentages.push(ioPercentage !== undefined && ioPercentage !== null && !isNaN(ioPercentage) ? ioPercentage : 0);
                
                // Handle C distance - use Infinity for missing values so Math.min works correctly  
                const cDist = node.metrics.c_dist;
                stats.cDists.push(cDist !== undefined && cDist !== null && !isNaN(cDist) ? cDist : Infinity);
            });
            
            // Build table rows
            const tbody = d3.select("#progress-table tbody");
            tbody.selectAll("tr").remove();
            
            Object.entries(iterationStats).forEach(([iteration, stats]) => {
                const bestReward = Math.max(...stats.rewards);
                const bestAsmDist = Math.min(...stats.asmDists);
                const bestIoPercentage = Math.max(...stats.ioPercentages);
                const bestCDist = Math.min(...stats.cDists);
                
                // Debug logging to help identify data inconsistencies
                console.log(`Iteration ${iteration}:`, {
                    asmDists: stats.asmDists,
                    bestAsmDist,
                    ioPercentages: stats.ioPercentages,
                    bestIoPercentage
                });
                
                tbody.append("tr")
                    .html(`
                        <td>${iteration}</td>
                        <td>${bestReward.toFixed(3)}</td>
                        <td>${bestAsmDist === Infinity ? 'N/A' : bestAsmDist.toFixed(3)}</td>
                        <td>${bestIoPercentage.toFixed(3)}</td>
                        <td>${bestCDist === Infinity ? 'N/A' : bestCDist.toFixed(3)}</td>
                    `);
            });
        }
        
        function setupEventListeners() {
            // Color metric selector
            d3.select("#colorMetric").on("change", function() {
                currentColorMetric = this.value;
                drawTree();
            });
            
            // Success filter
            d3.select("#showOnlySuccess").on("change", function() {
                showOnlySuccess = this.checked;
                drawTree();
            });
            
            // Modal close
            d3.select(".close").on("click", function() {
                document.getElementById('code-modal').style.display = 'none';
            });
            
            // Animation button
            d3.select("#animateSearch").on("click", animateSearch);
        }
        
        function animateSearch() {
            // Animate through iterations
            let currentIter = 0;
            const maxIter = Math.max(...nodes.map(n => n.iteration));
            
            const interval = setInterval(() => {
                // Show only nodes up to current iteration
                const visibleNodes = nodes.filter(n => n.iteration <= currentIter);
                // Re-draw with filtered nodes...
                
                currentIter++;
                if (currentIter > maxIter) {
                    clearInterval(interval);
                    drawTree(); // Show all nodes
                }
            }, 1000);
        }
        
        function hasSuccessfulDescendant(node) {
            // Check if any descendant is successful
            return nodes.some(n => 
                n.parent_id === node.id && 
                (n.success || hasSuccessfulDescendant(n))
            );
        }
        """
    
    def save_visualization(self, function_name: str, output_path: str):
        """Save the complete HTML visualization to file"""
        html_content = self.generate_html(function_name)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"Interactive visualization saved to: {output_path}")
        print(f"")
        print(f"🚀 To view the visualization:")
        print(f"   1. Run: python serve_visualizations.py")
        print(f"   2. Open http://localhost:8000 in your browser")
        print(f"")
        print(f"💡 This avoids CORS issues when loading code/prompt cache files")
        print(f"   (Direct file:// access won't work due to browser security)")

# Example usage function
def create_example_visualization():
    """Create an example visualization with mock data"""
    viz = SearchTreeVisualizer("debug_search_results")
    
    # Mock data for demonstration
    import random
    
    # Root generation
    viz.add_generation(
        iteration=0, parent_id="", 
        code="int factorial(int n) {\n    return n <= 1 ? 1 : n * factorial(n-1);\n}",
        prompt="Please implement a factorial function in C:\n\nThe function should take an integer n and return n! (n factorial).\nUse recursive approach.",
        reward=0.45, 
        metrics={"asm_dist": 0.23, "io_percentage": 0.6, "c_dist": 0.45, "io_correct": False},
        beam_rank=0, selected=True
    )
    
    # First iteration
    for i in range(2):
        reward = 0.5 + random.random() * 0.2
        viz.add_generation(
            iteration=1, parent_id="gen_0_0",
            code=f"int factorial(int n) {{\n    // Improved version {i+1}\n    if (n <= 1) return 1;\n    return n * factorial(n-1);\n}}",
            prompt=f"Edit the following C function to improve its performance and readability:\n\nOriginal code:\nint factorial(int n) {{\n    return n <= 1 ? 1 : n * factorial(n-1);\n}}\n\nGhidra decompiled version:\n[Ghidra output would be here]\n\nPlease fix any issues and optimize. Version {i+1}.",
            reward=reward,
            metrics={
                "asm_dist": 0.2 - i*0.05, 
                "io_percentage": 0.7 + i*0.1, 
                "c_dist": 0.35 - i*0.05,
                "io_correct": i == 1
            },
            beam_rank=i, selected=True
        )
    
    # Second iteration - expand both parents
    for parent_idx in range(2):
        for child_idx in range(2):
            reward = 0.6 + random.random() * 0.2
            success = reward > 0.75
            viz.add_generation(
                iteration=2, parent_id=f"gen_1_{parent_idx}",
                code=f"int factorial(int n) {{\n    // Generation 2.{parent_idx}.{child_idx}\n    if (n <= 1) return 1;\n    int result = 1;\n    for (int i = 2; i <= n; i++) result *= i;\n    return result;\n}}",
                prompt=f"Further optimize this factorial function based on compilation errors and ASM analysis:\n\nCurrent code:\nint factorial(int n) {{\n    if (n <= 1) return 1;\n    return n * factorial(n-1);\n}}\n\nASM distance: {0.2 - parent_idx*0.05:.3f}\nCompilation errors: None\nSuggestion: Consider iterative approach for better performance.\n\nParent: gen_1_{parent_idx}, Child: {child_idx}",
                reward=reward,
                metrics={
                    "asm_dist": 0.15 - child_idx*0.03, 
                    "io_percentage": 0.8 + child_idx*0.1, 
                    "c_dist": 0.25 - child_idx*0.05,
                    "io_correct": success
                },
                beam_rank=parent_idx*2 + child_idx, 
                selected=child_idx == 0  # Only first child selected for next iteration
            )
    
    # Save the visualization
    output_path = os.path.join("debug_search_results", "search_visualization.html")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    viz.save_visualization("factorial", output_path)
    
    return output_path

if __name__ == "__main__":
    # Create example visualization
    html_file = create_example_visualization()
    print(f"\nExample visualization created!")
    print(f"Open {html_file} in your browser to see the interactive beam search tree.")

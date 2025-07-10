

## based on LLM4Decomp
def decomp_create_prompt(input_data: str, input_type: str, opt_level: str = "O0") -> str:
    """Create a prompt for the LLM based on input type - exactly matching original research"""
    
    if input_type == "decompiled_source" or input_type == "decompile.source":
        # For decompiled code (pseudo code)
        before = "# This is the decompiled code:\n"
        after = "\n# What is the source code?\n"
        prompt = before + input_data.strip() + after
    elif input_type == "disassembly":
        # For assembly code - handle optimization levels like original research
        opts = {
            "O0": "# This is the assembly code:\n",
            "O1": "# This is the assembly code:\n", 
            "O2": "# This is the assembly code:\n",
            "O3": "# This is the assembly code:\n",
        }
        after = "\n# What is the source code?\n"
        before = opts.get(opt_level, "# This is the assembly code:\n")
        prompt = before + input_data.strip() + after
    else:
        raise ValueError(f"Unsupported input type: {input_type}")
    
    return prompt
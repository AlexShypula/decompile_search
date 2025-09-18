
import math
import numpy as np 

## Example Result Dictionary from the Eval Script 
# {'error_type': 'compilation_failed',
#   'compilation_failed': True,
#   'run_failed': False,
#   'io_correct': False,
#   'io_percentage': 0.0,
#   'asm_dist': 1.0,
#   'c_dist': 0.261363636363636},


def reward_func(result_dict: dict, 
                compilation_weight: float = .20,
                io_percentage_weight: float = .20,
                io_correct_weight: float = .20,
                asm_weight: float = .20,
                c_weight: float = .20, 
                logspace: bool = True) -> float:
    
    # check if the result_dict is valid
    if not isinstance(result_dict, dict):
        raise ValueError("result_dict must be a dictionary")
    
    if not all(key in result_dict for key in ["compilation_failed", "run_failed", "io_correct", "io_percentage", "asm_dist", "c_dist"]):
        raise ValueError(f"result_dict must contain the following keys: compilation_failed, run_failed, io_correct, io_percentage, asm_dist, c_dist, but got {result_dict.keys()}")
     
    # extra logic in case (e.g. non-exectuable stripped functions which cannot be linked and executed)
    asm_reward = 1 - result_dict["asm_dist"] if asm_weight > 0 else 0
    c_reward = 1 - result_dict["c_dist"] if c_weight > 0 else 0
    io_percentage_reward = result_dict["io_percentage"] / 100.0 if io_percentage_weight > 0 else 0
    io_correct_reward = 1 if result_dict["io_correct"] else 0 if io_correct_weight > 0 else 0
    compilation_reward = 1 - result_dict["compilation_failed"] if compilation_weight > 0 else 0
    
    if any(np.isnan(x) or x < 0 for x in [compilation_reward, io_percentage_reward, io_correct_reward, asm_reward, c_reward]):
        raise ValueError(f"Reward values cannot be negative or NaN, result_dict provided that led to the error: {result_dict}")
    
    un_normalized_reward = (
        compilation_weight * compilation_reward +
        io_percentage_weight * io_percentage_reward +
        io_correct_weight * io_correct_reward +
        asm_weight * asm_reward +
        c_weight * c_reward
    )
    
    un_normalized_reward = max(un_normalized_reward, 1e-10)
    
    reward = math.log(un_normalized_reward) if logspace else un_normalized_reward
    
    return reward
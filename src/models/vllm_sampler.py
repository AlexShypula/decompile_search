from src.utils.prompt import decomp_create_prompt
from vllm import LLM, SamplingParams
from typing import List, Callable
from transformers import AutoTokenizer

BUFFER_TOKENS = 32

class VLLMSampler:
    def __init__(self, model_name: str, 
                 tensor_parallel_size: int = 1, 
                 max_model_len: int = 4096, 
                 gpu_memory_utilization: float = 0.9, 
                 trust_remote_code: bool = True, 
                 n: int = 5, 
                 top_p: float = None, 
                 temperature: float = 1.0, 
                 stop_sequences: List[str] = None, 
                 max_tokens: int = 4096,
                 prompt_func: Callable = decomp_create_prompt):
        self.llm = LLM(model=model_name, tensor_parallel_size=tensor_parallel_size, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization, trust_remote_code=trust_remote_code)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.n = n
        self.top_p = top_p
        self.temperature = temperature
        self.stop_sequences = stop_sequences
        self.max_tokens = max_tokens
        self.prompt_func = prompt_func
        
        self.max_prompt_tokens = max_model_len // 2
        # self.sampling_params = SamplingParams(n=n, top_p=top_p, temperature=temperature, max_tokens=max_tokens)
        
    def _token_len(self, text: str) -> int:
        return len(self.tokenizer.encode(text))
    
    
    def _truncate_prompt(self, prompt: str, max_prompt_tokens: int) -> str:
        return self.tokenizer.decode(self.tokenizer.encode(prompt)[:max_prompt_tokens])
        

    def sample(self, input_data: str, input_type: str, opt_level: str = "O0", max_tokens: int = None) -> str:
        
        prompt = self.prompt_func(input_data, input_type, opt_level)
        prompt = self._truncate_prompt(prompt, self.max_prompt_tokens)
        
        if max_tokens is None:
            input_len = self._token_len(prompt)
            max_tokens = self.max_tokens - input_len - BUFFER_TOKENS
            
        
        sampling_params = SamplingParams(n=self.n, top_p=self.top_p, temperature=self.temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(prompt, sampling_params)
        return outputs
    
    def sample_batch(self, input_data: List[str], input_type: str, opt_level: str = "O0", max_tokens: int = None) -> List[str]:
        prompts = [self.prompt_func(input_data, input_type, opt_level) for input_data in input_data]
        prompts = [self._truncate_prompt(prompt, self.max_prompt_tokens) for prompt in prompts]
        
        if max_tokens is None:
            input_len = max([self._token_len(prompt) for prompt in prompts])
            max_tokens = self.max_tokens - input_len - BUFFER_TOKENS
            if max_tokens < 0:
                raise ValueError(f"Max tokens is too small for the input data. the max input length is {input_len} tokens, and we had max_tokens {self.max_tokens} tokens = self.max_tokens {self.max_tokens} - input_len {input_len} - BUFFER_TOKENS {BUFFER_TOKENS}")
            
        sampling_params = SamplingParams(n=self.n, top_p=self.top_p, temperature=self.temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(prompts, sampling_params)
        return outputs
        
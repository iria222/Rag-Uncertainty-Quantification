import gc

import torch
import json
from pathlib import Path
from rag_uncertainty.config import DEBUG_MODE, DEVICE, ALLOWED_QUANTIZATIONS
    
def free_model(model):
    """Free up memory used by the model.
    
    Args:
        model: The model to be freed.
    """
    if model is not None:
        if hasattr(model, "to"):
            try:
                model.to("cpu")
            except Exception:
                pass
        del model
        
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
    debug_print("Memory freed.")
    
def debug_print(message:str):
    """Prints messages only if debug mode is activate

    Args:
        message (str): debug message
    """
    if DEBUG_MODE:
        print(f"[DEBUG] {message}")
        
def validate_quantization(quantization: str | None) -> str |None:
    if quantization not in ALLOWED_QUANTIZATIONS:
        allowed = ", ".join(sorted(map(repr, ALLOWED_QUANTIZATIONS)))
        raise ValueError(
            f"Quantization value not valid: {quantization}."
            f"The allowed values are: {allowed}"
        )
    return quantization

def move_inputs_to_cpu(module, args, kwargs):
    """Moves all input tensors to CPU before the forward pass.
    
    Args:
        module: The model module.
        args: Positional arguments for the forward pass.
        kwargs: Keyword arguments for the forward pass.
    """
    args = tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args)
    kwargs = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in kwargs.items()}
    return args, kwargs

def move_output_to_gpu(module, args, output):
    """Moves the output tensor to GPU after the forward pass.

    Args:
        module: The model module.
        output: The output tensor from the forward pass.

    Returns:
        The output tensor on GPU.
    """
    return output.to("cuda:0")

def move_inputs_to_gpu(module, args, kwargs):
    args = tuple(a.to("cuda:0") if torch.is_tensor(a) else a for a in args)
    kwargs = {k: (v.to("cuda:0") if torch.is_tensor(v) else v) for k, v in kwargs.items()}
    return args, kwargs



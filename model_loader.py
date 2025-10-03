# model_loader.py
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

def load_model(model_name: str = "distilgpt2", device: int = -1):
    """
    Load tokenizer + causal LM into a text-generation pipeline.
    device=-1 -> CPU, device>=0 -> GPU index
    Returns: (generator_pipeline, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Ensure pad token exists (many small causal models have no pad token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    gen_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device  # -1 for CPU
    )
    return gen_pipeline, tokenizer

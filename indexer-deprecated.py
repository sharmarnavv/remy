from byaldi import RAGMultiModalModel
from transformers import BitsAndBytesConfig 
from colpali_engine.models import ColPali
import torch
import functools
import os

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Monkey patch ColPali.from_pretrained to inject quantization_config
# This is necessary because byaldi's wrapper does not expose quantization_config
original_from_pretrained = ColPali.from_pretrained

@functools.wraps(original_from_pretrained)
def patched_from_pretrained(*args, **kwargs):
    kwargs['quantization_config'] = quantization_config
    kwargs['device_map'] = "auto"
    return original_from_pretrained(*args, **kwargs)

ColPali.from_pretrained = patched_from_pretrained

os.environ["BITSANDBYTES_LOAD_IN_4BIT"] = "1"

def create_index():
    docs_path = "./docs"
    index_name = "visual_index_v1"

    print("Loading ColPali model...")

    model = RAGMultiModalModel.from_pretrained(
        "vidore/colpali-v1.2",
        verbose=10,
        # quantization_config=quantization_config,
        device_map="auto"
    )

    print("Model loaded.")
    print(f"Indexing documents from {docs_path}...")

    model.index(
        input_path=docs_path,
        index_name=index_name,
        store_collection_with_index=True,
        overwrite=True
    )    

    print("Indexing complete.")
    print(f"Index saved to {index_name}")

if __name__ == "__main__":
    create_index()
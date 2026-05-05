import torch
try:
    import litert_torch as litert
except ImportError:
    import ai_edge_torch as litert # Fallback for older installs

from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

class GemmaLiteRTWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, input_ids):
        return self.model(input_ids).logits

def export_to_litert():
    model_id = "./fused_model"
    output_path = "function_gemma.tflite"
    
    print(f"Loading fused model from {model_id}...")
    
    # Using 'cpu' explicitly to avoid acceleration issues during export
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    
    wrapped_model = GemmaLiteRTWrapper(model)
    wrapped_model.eval()

    # Define sample input (Sequence length 128)
    sample_input = torch.randint(0, 32000, (1, 128)).long()

    print(f"Converting to LiteRT using {litert.__name__}...")
    # This is the official Google-maintained cross-platform export path
    edge_model = litert.convert(wrapped_model, (sample_input,))
    
    print(f"Saving to {output_path}...")
    edge_model.export(output_path)
    print(f"\n✅ Success! Created {output_path} for your Android target.")

if __name__ == "__main__":
    if not Path("./fused_model").exists():
        print("Error: fused_model directory not found. Please run the mlx_lm.fuse command first.")
    else:
        try:
            export_to_litert()
        except Exception as e:
            print(f"\n❌ Export failed: {e}")
            print("\nTip: Try installing dependencies: uv add accelerate litert-torch")

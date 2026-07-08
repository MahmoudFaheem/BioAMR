import os
from pathlib import Path
from optimum.exporters.onnx import main_export

# CHANGE THIS to your exact online model identifier string
model_path = "facebook/esm2_t6_8M_UR50D" 
output_path = Path("C:\\abc\\amr_onnx_model")

print(f"Exporting online model {model_path} directly to ONNX...")
try:
    main_export(
        model_name_or_path=model_path,
        output=output_path,
        task="feature-extraction", # ESM models use feature-extraction for sequence embeddings
        library_name="transformers"
    )
    print("\nSUCCESS! Check C:\\abc\\amr_onnx_model for your web weights.")
except Exception as e:
    print(f"\nExport failed. Error details: {e}")
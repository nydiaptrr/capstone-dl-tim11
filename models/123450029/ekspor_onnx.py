
from pathlib import Path
import sys
import torch

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from run import bangun_model

CHECKPOINT = AKAR / "results" / "123450029" / "bmin" / "seed_3" / "transformer_state.pt"
OUTPUT = AKAR / "results" / "123450029" / "bmin" / "seed_3" / "transformer.onnx"

model = bangun_model()
state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

contoh = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    (contoh,),
    str(OUTPUT),
    input_names=["citra"],
    output_names=["logits"],
    dynamic_axes={
        "citra": {0: "batch"},
        "logits": {0: "batch"},
    },
    opset_version=18,
    dynamo=False,
)

print(f"ONNX berhasil dibuat: {OUTPUT}")
print(f"Ukuran: {OUTPUT.stat().st_size / 1024:.2f} KB")

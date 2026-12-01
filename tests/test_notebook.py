import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_manual_autoencoder_update_matches_autograd():
    import numpy as np
    import torch
    ns = load_definitions("fashion_mnist.ipynb", {"activate", "activation_gradient", "softmax", "make_network", "forward", "batch_loss", "update_batch"}, {"torch": torch, "np": np, "DEVICE": torch.device("cpu"), "SEED": 42})
    model = ns["make_network"]([4, 3, 4], dtype=torch.float64)
    x = torch.tensor([[.1, .2, .4, .7], [.8, .3, .6, .2]], dtype=torch.float64)
    weights = [w.clone().requires_grad_() for w in model["W"]]
    biases = [b.clone().requires_grad_() for b in model["b"]]
    pred = torch.sigmoid(torch.sigmoid(x @ weights[0] + biases[0]) @ weights[1] + biases[1])
    ((pred - x) ** 2).mean().backward()
    lr = 0.01
    ns["update_batch"](model, x, x, lr)
    for actual, old in zip(model["W"] + model["b"], weights + biases):
        torch.testing.assert_close(actual, old.detach() - lr * old.grad, atol=1e-10, rtol=1e-8)

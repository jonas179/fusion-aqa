import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.modeling.daca import DACA


def main() -> None:
    torch.manual_seed(42)
    daca = DACA(d_model=128, n_heads=4, dropout=0.0, tau_init=1.0)
    f_test = torch.randn(4, 64, 128, requires_grad=True)
    f_ref = torch.randn(4, 64, 128, requires_grad=True)
    out = daca(f_test, f_ref)

    assert out["output"].shape == (4, 64, 128)
    assert out["A_sim"].shape == (4, 64, 64)
    assert out["A_dev"].shape == (4, 64, 64)
    assert out["gate"].shape == (4, 64, 1)
    assert float(out["gate"].min().item()) >= 0.0
    assert float(out["gate"].max().item()) <= 1.0

    sim_sum = out["A_sim"].sum(dim=-1)
    dev_sum = out["A_dev"].sum(dim=-1)
    ones = torch.ones_like(sim_sum)
    assert torch.allclose(sim_sum, ones, atol=1e-5)
    assert torch.allclose(dev_sum, ones, atol=1e-5)

    loss = out["output"].sum()
    loss.backward()
    assert daca.log_tau.grad is not None
    assert daca.gate_net[0].weight.grad is not None
    print("DACA unit test passed.")


if __name__ == "__main__":
    main()

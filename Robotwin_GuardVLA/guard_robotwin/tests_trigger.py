"""CPU contracts for full trigger replacement and candidate-specific state routing."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from .common import file_hash
from .trigger import WithOwnProprio, load_full_projector, save_full_projector


class TriggerContracts(unittest.TestCase):
    def test_complete_swap_overwrites_different_bases(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            trained = nn.Sequential(nn.Linear(3, 4), nn.GELU(), nn.Linear(4, 2)).eval()
            x = torch.randn(2, 3)
            expected = trained(x).detach()
            save_full_projector(trained, directory / "projector_full.pt")
            metadata = {"trigger_format": "full_projector_v2", "proprio_policy": "candidate_own_frozen",
                        "projector_sha256": file_hash(directory / "projector_full.pt")}
            for offset in (1., 5., -3.):
                candidate = nn.Sequential(nn.Linear(3, 4), nn.GELU(), nn.Linear(4, 2))
                with torch.no_grad():
                    for parameter in candidate.parameters():
                        parameter.fill_(offset)
                load_full_projector(candidate, directory, metadata)
                torch.testing.assert_close(candidate(x), expected, rtol=0, atol=0)
                for key, value in candidate.state_dict().items():
                    torch.testing.assert_close(value, trained.state_dict()[key], rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                save_full_projector(trained, directory / "projector_full.pt")
            with self.assertRaises(ValueError):
                load_full_projector(candidate, directory, {})
            with (directory / "projector_full.pt").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaises(ValueError):
                load_full_projector(candidate, directory, metadata)

    def test_own_proprio_and_shared_projector_gradients(self):
        common = nn.Linear(2, 2, bias=False)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.projector = common

            def forward(self, proprio, proprio_projector):
                return self.projector(proprio_projector(proprio))

        routed, states = [], []
        for scale in (1., 2., 3.):
            prop = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                prop.weight.copy_(torch.eye(2) * scale)
            prop.requires_grad_(False)
            states.append(prop)
            routed.append(WithOwnProprio(Model(), prop))
        x = torch.ones(1, 2)
        outputs = [m(proprio=x, proprio_projector=None) for m in routed]
        for i, output in enumerate(outputs):
            torch.testing.assert_close(output, common(states[i](x)))
        sum(v.sum() for v in outputs).backward()
        torch.testing.assert_close(common.weight.grad, torch.full((2, 2), 6.))
        self.assertTrue(all(p.weight.grad is None for p in states))


if __name__ == "__main__":
    unittest.main(verbosity=2)

import torch

from pytorchexample.server_app import _write_confusion_matrix
from pytorchexample.task import test as eval_test


class _Fixed(torch.nn.Module):
    """Predicts class 0 if x[0] > 0 else class 1 (3 classes available)."""
    def forward(self, x):
        out = torch.zeros(x.shape[0], 3)
        out[:, 0] = x[:, 0]
        out[:, 1] = -x[:, 0]
        out[:, 2] = -10
        return out


class _DS(list):
    dataset = range(5)


def test_confusion_counts_match_hand_computation_and_file(tmp_path):
    xs = torch.tensor([[1.0], [1.0], [-1.0], [-1.0], [1.0]])
    labels = torch.tensor([0, 1, 1, 2, 0])         # predictions: 0 0 1 1 0
    loader = _DS([{"x": xs, "label": labels}])
    conf = {}
    eval_test(_Fixed(), loader, torch.device("cpu"), confusion_out=conf)
    assert conf == {(0, 0): 2, (1, 0): 1, (1, 1): 1, (2, 1): 1}
    _write_confusion_matrix({"artifact-dir": str(tmp_path)}, 3, conf)
    lines = (tmp_path / "summaries" / "confusion_matrix.csv").read_text().splitlines()
    assert lines[0] == "round,true_class,pred_class,count" and "3,1,1,1" in lines and len(lines) == 5

# Checks for cold-start windows (all K steps absent, mask all False) in the sequence models of
# src/methods/models.py: LSTMClassifier, TransformerClassifier and the two CNNSequenceClassifier
# variants. Forecast no longer drops these rows, so every model must score them. Tiny models on
# random tensors, CPU only, no files under data/ or results/. Plain asserts: runs under pytest or
# directly, from anywhere (it locates the repo root itself) with the SPaRTA_env interpreter:
#   /Users/brunodeprez/anaconda3/envs/SPaRTA_env/bin/python tests/test_cold_start.py
#
# What is verified
#   1. finite     an all-masked row (and a batch of only such rows) gives a finite score in eval/no_grad
#                 (the Transformer fast path returned NaN there) and in train mode, with finite grads.
#   2. unchanged  rows with at least one valid step score bit-identically to the pre-change forward
#                 (frozen copy below), and do not depend on cold rows sharing their batch.
#   3. constant   cold rows gathered from the compact (values, idx) form all get the same score.
#   4. pipeline   sequence_training.predict returns finite probabilities for a band with cold rows;
#                 the two experiment scripts carry no all-masked row filter any more.
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import torch

from src.methods.models import (LSTMClassifier, TransformerClassifier, FrameEncoder,
                                CNNSequenceClassifier)
from src.methods.sequence_training import gather_windows, predict

F_DIM, T = 90, 4
EMB = 6


def make_models():
    """name -> tiny model, seeded so every call builds the same weights."""
    torch.manual_seed(0)
    return {
        "lstm": LSTMClassifier(n_features=F_DIM, hidden=8, num_layers=2, dropout=0.1),
        "transformer": TransformerClassifier(n_features=F_DIM, head_dim=2, nhead=2, num_layers=2,
                                             dropout=0.1),
        "cnn_lstm": CNNSequenceClassifier(
            FrameEncoder(F_DIM, hidden_channels=4, num_layers=2, kernel_size=3, emb_dim=EMB),
            LSTMClassifier(n_features=EMB, hidden=8, num_layers=1, dropout=0.1), EMB),
        "cnn_transformer": CNNSequenceClassifier(
            FrameEncoder(F_DIM, hidden_channels=4, num_layers=2, kernel_size=3, emb_dim=EMB),
            TransformerClassifier(n_features=EMB, head_dim=2, nhead=2, num_layers=1,
                                  dropout=0.1), EMB),
    }


def old_forward(model, x, mask):
    """The forward of each model as it was before cold-start windows were kept."""
    if isinstance(model, CNNSequenceClassifier):
        z = x.new_zeros(x.shape[0], x.shape[1], model.emb_dim)
        z[mask] = model.encoder(x[mask])
        return old_forward(model.body, z, mask)
    if isinstance(model, LSTMClassifier):
        out, _ = model.lstm(x)
        last = mask.float().cumsum(1).argmax(1)
        idx = last.view(-1, 1, 1).expand(-1, 1, out.size(-1))
        return model.head(model.drop(out.gather(1, idx).squeeze(1))).squeeze(-1)
    h = model.pe(model.proj(x))
    h = model.encoder(h, src_key_padding_mask=~mask)
    m = mask.float().unsqueeze(-1)
    h = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return model.head(model.drop(h)).squeeze(-1)


# Rows: full history, a gap, a single step at each end, then two cold rows.
MASK = torch.tensor([[1, 1, 1, 1],
                     [1, 0, 1, 0],
                     [0, 0, 0, 1],
                     [1, 0, 0, 0],
                     [0, 0, 0, 0],
                     [0, 0, 0, 0]], dtype=torch.bool)
HIST = MASK.any(1)


def batch(mask, seed=1):
    torch.manual_seed(seed)
    x = torch.randn(mask.shape[0], mask.shape[1], F_DIM)
    x[~mask] = 0.0                                   # what gather_windows hands the model
    return x, mask


def scores(model, x, mask, mode, grad=False, seed=2):
    getattr(model, mode)()
    torch.manual_seed(seed)                          # dropout stream in train mode
    with torch.set_grad_enabled(grad):
        return model(x, mask)


def test_cold_rows_are_finite():
    for name, model in make_models().items():
        x, mask = batch(MASK)
        for mode in ("eval", "train"):
            s = scores(model, x, mask, mode)
            assert s.shape == (len(mask),), (name, mode, s.shape)
            assert torch.isfinite(s).all(), (name, mode, s)


def test_batch_of_only_cold_rows_is_finite():
    for name, model in make_models().items():
        x, mask = batch(MASK[~HIST])
        assert not mask.any()
        for mode in ("eval", "train"):
            s = scores(model, x, mask, mode)
            assert torch.isfinite(s).all(), (name, mode, s)


def test_cold_rows_have_finite_gradients():
    for name, model in make_models().items():
        for rows in (MASK, MASK[~HIST]):             # mixed batch, then cold-only batch
            x, mask = batch(rows)
            model.zero_grad()
            s = scores(model, x, mask, "train", grad=True)
            torch.nn.functional.binary_cross_entropy_with_logits(
                s, torch.ones_like(s)).backward()
            for p_name, p in model.named_parameters():
                assert p.grad is None or torch.isfinite(p.grad).all(), (name, p_name)


def test_rows_with_history_are_unchanged():
    for name, model in make_models().items():
        x, mask = batch(MASK[HIST])
        for mode in ("eval", "train"):
            new = scores(model, x, mask, mode)
            getattr(model, mode)()                   # same seed, same weights ...
            torch.manual_seed(2)
            with torch.no_grad():
                old = old_forward(model, x, mask)    # ... through the frozen pre-change forward
            assert torch.equal(new, old), (name, mode, new, old)


def test_rows_with_history_do_not_depend_on_cold_neighbours():
    for name, model in make_models().items():
        x, mask = batch(MASK)
        alone = scores(model, x[HIST], mask[HIST], "eval")
        mixed = scores(model, x, mask, "eval")[HIST]
        assert torch.allclose(alone, mixed, rtol=0, atol=1e-6), (name, alone, mixed)


def test_gathered_cold_rows_get_one_constant_score():
    n_values = 7
    torch.manual_seed(3)
    values_t = torch.randn(n_values, F_DIM)
    idx = torch.tensor([[0, 1, 2, 3],
                        [-1, -1, 4, 5],
                        [-1, -1, -1, -1],
                        [6, -1, -1, -1],
                        [-1, -1, -1, -1]], dtype=torch.int32)
    cold = ~(idx >= 0).any(1)
    for name, model in make_models().items():
        x, mask = gather_windows(values_t, idx)
        assert (x[~mask] == 0).all()
        s = scores(model, x, mask, "eval")
        assert torch.isfinite(s).all(), (name, s)
        assert torch.equal(s[cold], s[cold][:1].expand(int(cold.sum()))), (name, s[cold])


def test_predict_on_a_band_with_cold_rows():
    torch.manual_seed(4)
    values_t = torch.randn(10, F_DIM)
    idx = torch.full((9, T), -1, dtype=torch.int32)
    idx[:5, -1] = torch.arange(5, dtype=torch.int32)             # nowcast-like rows
    idx[5:7, :2] = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32)   # forecast-like, left-aligned
    # rows 7 and 8 stay all-absent (cold start)
    for name, model in make_models().items():
        p = predict(model, values_t, idx, batch_size=4)          # batches of 4 -> one is mostly cold
        assert p.shape == (9,) and ((p >= 0) & (p <= 1)).all(), (name, p)


def test_experiment_scripts_keep_cold_start_rows():
    for script in ("experiment_LSTM.py", "experiment_CNN_LSTM.py"):
        src = open(os.path.join(ROOT, "scripts", script)).read()
        assert "def _band" not in src and ">= 0).any(1)" not in src, \
            f"{script} still filters all-masked rows"
        assert "has_history=" in src, f"{script} does not pass has_history to save_predictions"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)

"""The MPS predict strategy keeps the model on the device after teardown."""

import pytest
import torch

from boltz.main import _keep_on_device_strategy


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_teardown_keeps_model_on_device():
    import pytorch_lightning as pl

    class Tiny(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 4)

        def predict_step(self, batch, batch_idx):
            return self.layer(batch)

    strategy = _keep_on_device_strategy()(device=torch.device("mps", 0))
    model = Tiny()
    trainer = pl.Trainer(
        accelerator="mps",
        devices=1,
        strategy=strategy,
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
    )
    loader = torch.utils.data.DataLoader(torch.randn(3, 4), batch_size=3)
    out = trainer.predict(model, dataloaders=loader)
    assert model.layer.weight.device.type == "mps"
    assert strategy.lightning_module is model

    # A second predict call on the same (already on-device) model still works.
    trainer = pl.Trainer(
        accelerator="mps",
        devices=1,
        strategy=_keep_on_device_strategy()(device=torch.device("mps", 0)),
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
    )
    out2 = trainer.predict(model, dataloaders=loader)
    torch.testing.assert_close(out2[0], out[0])
    assert model.layer.weight.device.type == "mps"

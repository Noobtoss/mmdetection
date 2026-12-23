from functools import partial
from typing import Optional, Union
import torch
import numpy as np
from mmengine.analysis import FlopAnalyzer, parameter_count
from mmengine.dist import master_only
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.registry import HOOKS, VISBACKENDS
from mmengine.visualization import WandbVisBackend as _WandbVisBackend


@HOOKS.register_module(name=['WandbModelParamsHook', 'WandbModelMetricsHook'])
class WandbModelParamsHook(Hook):
    @master_only
    @torch.no_grad()
    def before_train(self, runner):
        if runner.val_loop is None:
            return

        dataloader = runner.val_dataloader
        batch = dataloader.collate_fn([dataloader.dataset[0]])
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        training = model.training
        forward = model.forward
        model.eval()
        data = model.data_preprocessor(batch, training=False)
        model.forward = partial(forward, data_samples=data['data_samples'])
        gflops = round(FlopAnalyzer(model, data['inputs']).total() / 1e9, 3)
        model.forward = forward
        model.train(training)

        runner.logger.info(f"Estimated GFLOPs for input {tuple(data['inputs'].shape)}: {gflops}")
        runner.visualizer.get_backend('WandbVisBackend').add_scalars({
            'model/params': parameter_count(model)[''],
            'model/gflops': gflops,
        })


@VISBACKENDS.register_module(force=True)
class WandbVisBackend(_WandbVisBackend):
    train_prefix: str = 'train'
    train_scalars = ['loss', 'logging', 'lr']  # substrings to match

    def _add_prefix(self, name):
        # Acceptable issue: Loss names such as d0.loss_cls and enc_loss_cls remain outside train/.
        if any(name == kw or name.startswith(kw + '_') for kw in self.train_scalars):
            return f'{self.train_prefix}/{name}'
        return name

    def add_scalar(self,
                    name: str,
                    value: Union[int, float, torch.Tensor, np.ndarray],
                    step: int = 0,
                    **kwargs) -> None:
        name = self._add_prefix(name)
        super().add_scalar(name, value, step, **kwargs)

    def add_scalars(self,
                     scalar_dict: dict,
                     step: int = 0,
                     file_path: Optional[str] = None,
                     **kwargs) -> None:
        scalar_dict = {
            self._add_prefix(k): v
            for k, v in scalar_dict.items()
        }
        super().add_scalars(scalar_dict, step, file_path, **kwargs)

import argparse
import torch
from pathlib import Path
from omegaconf import OmegaConf

from .train import Trainer
from .utils.hydra import compose
from .utils.misc import distprint

class JepaTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        # opt-in: trajectory-level regularizer on top of the (unchanged) patch loss
        self.trajreg = None
        if cfg.model.get("trajreg", False):
            from .regularizers.trajreg import TrajReg
            self.trajreg = TrajReg.from_cfg(cfg.train)

    def print_step0_terms(self, loss_dict, reg, logs):
        """First step of this process: patch VICReg term vs TrajReg term side by side (order-of-magnitude check)."""
        tc, tr = self.cfg.train, self.trajreg
        f = lambda v: f"{float(v.detach() if torch.is_tensor(v) else v):10.4f}"
        patch = loss_dict['loss']
        lines = [f"[trajreg step-0] {'patch loss (VICReg)':<28}{f(patch)}"]
        for key, name, coef in [('repr_loss', 'sim', tc.get('sim_coeff', 1)), ('std_loss', 'std', tc.get('std_coeff', 1)),
                                ('cov_loss', 'cov', tc.get('cov_coeff', 1))]:
            if key in loss_dict:
                lines.append(f"[trajreg step-0]   {name + ' (x' + str(coef) + ')':<26}{f(coef * loss_dict[key])}")
        lines.append(f"[trajreg step-0] {'TrajReg total (beta=' + str(tr.beta) + ')':<28}{f(reg)}")
        for key, w in [('traj_A', tr.w_A), ('traj_var', tr.w_var), ('traj_cov', tr.w_cov)]:
            lines.append(f"[trajreg step-0]   {key + ' (x' + str(w) + ')':<26}{f(tr.beta * w * logs[key])}   raw {f(logs[key])}")
        lines.append(f"[trajreg step-0] ratio TrajReg / patch = {float(reg.detach()) / max(float(patch.detach()), 1e-12):.3f}   (k={tr.k})")
        distprint("\n".join(lines), local_rank=self.rank)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        ctx_embed = encoder(batch['context'])
        tgt_embed = encoder(batch['target'])
        pred = predictor(ctx_embed)
        
        # Compute loss on projected embeddings
        if len(pred.shape) < 5:
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))
        else:
            loss_dict = loss_fn(pred, tgt_embed)

        if self.trajreg is not None:
            reg, logs = self.trajreg(ctx_embed, tgt_embed)
            if not getattr(self, "_printed_step0", False):
                self._printed_step0 = True
                self.print_step0_terms(loss_dict, reg, logs)
            loss_dict = dict(loss_dict)
            loss_dict['loss_patch'] = loss_dict['loss']
            loss_dict['loss'] = loss_dict['loss'] + reg
            loss_dict.update(logs)

        return pred, loss_dict

if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("fork", force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, default=f"{Path(__file__).parent.parent}/configs/train_grayscott.yml")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--encoder_path", type=str, default=None)
    parser.add_argument("--predictor_path", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    # cfg.train.encoder_path = args.encoder_path
    # cfg.train.predictor_path = args.predictor_path
    
    cfg.model.objective = "jepa"

    print(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = JepaTrainer(cfg)
    trainer.train()
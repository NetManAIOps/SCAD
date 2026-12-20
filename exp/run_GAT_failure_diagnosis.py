from SCAD.config import SCADConfig
from SCAD.models import get_GAT_model
from SCAD.workflow import train_exp_CFL
import numpy as np
import random
import torch as th

np.random.seed(0)
random.seed(0)
th.manual_seed(0)

if __name__ == '__main__':
    # logger.info("Disable JIT because of DGL")
    # set_jit_enabled(False)
    config = SCADConfig().parse_args()
    config.max_epoch = 50  # 3000
    config.early_stopping_epoch_patience = 10  # 500
    config.flush_dataset_cache = False
    print(f"[DEBUG] config:\n{config}")
    train_exp_CFL(config, get_GAT_model, plot_model=False)

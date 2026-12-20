from SCAD.config import SCADConfig
from SCAD.models.get_model import get_DNN_model
from SCAD.workflow import train_exp_CFL
import numpy as np
import random
import torch as th

np.random.seed(0)
random.seed(0)
th.manual_seed(0)

if __name__ == '__main__':
    config = SCADConfig().parse_args()
    config.max_epoch = 500  # 3000
    config.early_stopping_epoch_patience = 100  # 500
    config.cfc_loss = "none"
    config.flush_dataset_cache = False
    print(f"[DEBUG] config:\n{config}")
    train_exp_CFL(config, get_DNN_model, plot_model=False)

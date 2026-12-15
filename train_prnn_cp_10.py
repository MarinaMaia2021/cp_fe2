"""
Trains a PRNN-CP with 8 points from scratch on the 10 training paths (dt 0.002). The 5
validation paths (dt 0.002) choose the best parameters; the test paths are never used here.

    python train_prnn_cp_val.py [time limit in s, default 600]
"""
import os, sys, glob, time
CORE = '' # os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'); sys.path.insert(0, CORE)
import numpy as np
import prnn_jax_cp as M
from trainer_cp import TrainerCP, stack_paths


limit = float(sys.argv[1]) if len(sys.argv) > 1 else 1200.0
train = stack_paths(sorted(glob.glob('paths/train/path_seed_*.txt')))
validation = stack_paths(sorted(glob.glob('paths/validation/path_seed_*.txt')))
print('train', train[0].shape, 'validation', validation[0].shape, flush=True)

model, params, mat = M.create_prnn_cp_model(os.path.join(CORE, 'cp_rve_box_8grain_coarse', 'rve8.tess'),
                                            os.path.join(CORE, 'input_slip_sys.txt'), n_matpts=16)
trainer = TrainerCP(model, params, mat, learning_rate=1e-2, max_epochs=100000)
trainer.set_normalization(train[1])
print('normalization bounds [MPa]', np.round(np.array(trainer.scale), 1), flush=True)
t = time.time()
trainer.train(train, validation, batch_size=4, patience=100, interval=1, checkpoint='prnn_cp_8pts_val',
              checkpoint_every=10, time_limit=limit)
print(f'training time {time.time() - t:.0f} s, epochs {trainer.epoch + 1}, best validation loss {trainer.best_val:.4e}', flush=True)
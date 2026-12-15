# One network of study train20_val20, 8-grain RVE.
# Run: python train_network.py rve8_train20_val20_K16_key0.pro
rve        = "rve8"
points     = 16
key        = 0
loading    = "gp"
data_name  = "standard"
n_train    = 20
n_val      = 20
decoder    = "fixed"
encoder    = "3x3"
lr         = 0.001
batch_size = 2
epochs     = 1000
interval   = 10
patience   = 40

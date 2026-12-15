# One network of study train40_val20, 8-grain RVE.
# Run: python train_network.py rve8_train40_val20_K16_key4.pro
rve        = "rve8"
points     = 16
key        = 4
loading    = "gp"
data_name  = "standard"
n_train    = 40
n_val      = 20
decoder    = "fixed"
encoder    = "3x3"
lr         = 0.001
batch_size = 2
epochs     = 1000
interval   = 10
patience   = 40

# One network of study train40_val10, 100-grain RVE.
# Run: python train_network.py rve100_train40_val10_K16_key2.pro
rve        = "rve100"
points     = 16
key        = 2
loading    = "gp"
data_name  = "standard"
n_train    = 40
n_val      = 10
decoder    = "fixed"
encoder    = "3x3"
lr         = 0.001
batch_size = 2
epochs     = 1000
interval   = 20
patience   = 100

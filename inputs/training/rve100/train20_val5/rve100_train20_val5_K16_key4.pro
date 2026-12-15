# One network of study train20_val5, 100-grain RVE.
# Run: python train_network.py rve100_train20_val5_K16_key4.pro
rve        = "rve100"
points     = 16
key        = 4
loading    = "gp"
data_name  = "standard"
n_train    = 20
n_val      = 5
decoder    = "fixed"
encoder    = "3x3"
lr         = 0.001
batch_size = 2
epochs     = 1000
interval   = 10
patience   = 40

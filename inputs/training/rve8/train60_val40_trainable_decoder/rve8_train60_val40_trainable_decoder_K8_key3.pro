# One network of study train60_val40_trainable_decoder, 8-grain RVE.
# Run: python train_network.py rve8_train60_val40_trainable_decoder_K8_key3.pro
rve        = "rve8"
points     = 8
key        = 3
loading    = "gp"
data_name  = "standard"
n_train    = 60
n_val      = 40
decoder    = "trainable"
encoder    = "3x3"
lr         = 0.001
batch_size = 2
epochs     = 1000
interval   = 10
patience   = 40

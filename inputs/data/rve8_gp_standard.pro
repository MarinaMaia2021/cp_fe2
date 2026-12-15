# Data set gp/standard of the 8-grain RVE (the reported 8-grain results).
# Run: python generate_data.py rve8_gp_standard.pro
rve                    = "rve8"
loading                = "gp"
data_name              = "standard"
n_train                = 60
n_validation           = 40
n_test                 = 40
time_step              = 0.002
gp_points              = 60
correlation_length     = 20
strain_variance        = 0.0008
max_volumetric_strain  = 0.002
increments_per_gp_step = 5
parallel_runs          = 2
max_runs               =

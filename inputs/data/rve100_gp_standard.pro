# Data set gp/standard of the 100-grain RVE (the reported 100-grain results).
# Run: python generate_data.py rve100_gp_standard.pro
rve                    = "rve100"
loading                = "gp"
data_name              = "standard"
n_train                = 40
n_validation           = 20
n_test                 = 20
time_step              = 0.002
gp_points              = 13
correlation_length     = 4
strain_variance        = 0.0008
max_volumetric_strain  = 0.002
increments_per_gp_step = 5
parallel_runs          = 2
max_runs               =

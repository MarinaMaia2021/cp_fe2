# Data set gp/standard_dt0.0002 of the 100-grain RVE (test paths 201-205 again with a 10 times smaller time step; not used in the reported results).
# Run: python generate_data.py rve100_gp_standard_dt0.0002.pro
rve                    = "rve100"
loading                = "gp"
data_name              = "standard_dt0.0002"
n_train                = 0
n_validation           = 0
n_test                 = 5
time_step              = 0.0002
gp_points              = 13
correlation_length     = 4
strain_variance        = 0.0008
max_volumetric_strain  = 0.002
increments_per_gp_step = 5
parallel_runs          = 2
max_runs               =

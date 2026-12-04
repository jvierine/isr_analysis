# Sanya incoherent scatter radar analysis

The [Sanya processing manual](sanya/README.md) gives the build commands, JSON configuration, required data files, HDF5 outputs, and source locations for alternating-code, 480 µs long-pulse, and tri-static fits.

The [alternating-code inversion notes](FULL_PROFILE.md) describe the range response and profile model. The [2 ms long-pulse processor](ulp2ms/) has its own build and input format.

Alternating-code v2 products use 20 µs baud cells (3.00 km in slant range) below 400 km. Higher gates group consecutive cells. Use each beam's stored gate edges for altitude plots. The older 50 km products use a different grid. The fitted line-of-sight velocity is positive toward the radar.

# Twisted Gyroid Midsurface Mesh Generator

This repository contains a Python script for generating primitive and twisted
Gyroid midsurface meshes for shell-based finite element modelling.

The script generates the Gyroid geometry, applies a user-defined twist rate,
clips the surface into a cylindrical domain, performs surface cleanup and
remeshing, checks the mesh quality, and exports the final mesh as an STL file.

## Main User Inputs

For normal use, only two parameters need to be adjusted:

```python
twist_rate_deg_per_mm = 10.0
target_edge_length = 0.20

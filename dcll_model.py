import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats
import math
import argparse
from openmc_source_plotter import plot_source_position, plot_source_direction

model = openmc.Model.from_model_xml("model.xml")


def make_mesh_filter():
    """
    Cylindrical Structured mesh over toroidal geometry
    """
    r_grid = np.linspace(0, 1200, 200)
    z_grid = np.linspace(-300, 300, 200)
    phi_grid = np.linspace(0, 2 * np.pi)

    mesh = openmc.CylindricalMesh(
        r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=1
    )

    mesh_filter = openmc.MeshFilter(mesh)

    return mesh_filter


def make_mesh_tally(mesh_filter):
    """
    Heating and tritium production tally
    """
    tally = openmc.Tally()
    tally.filters = [mesh_filter]
    tally.scores = ["heating", "H3-production"]
    return tally


def make_mesh_vtk(model):
    """
    VTK file for plotting mesh in Paraview
    """
    statepoint = model.run()
    with openmc.StatePoint(statepoint) as sp:
        meshes = sp.meshes
    meshes[1].write_data_to_vtk(filename="test.vtk")

def define_settings():
    settings=openmc.Settings()
    settings.particles = 100000
    settings.batches = 10
    settings.run_mode = "fixed source"
    return settings

def define_source():
    """
    DT neutron source, ring in the center of the plasma
    """
    source = openmc.Source()
    radius = openmc.stats.Discrete([800.0], [1])  # major radius
    z_values = openmc.stats.Discrete([0], [1])
    angle = openmc.stats.Uniform(a=0.0, b=2 * np.pi)

    source.space = openmc.stats.CylindricalIndependent(
        r=radius, phi=angle, z=z_values, origin=(0.0, 0.0, 0.0)
    )
    source.angle = openmc.stats.Isotropic()
    source.energy = openmc.stats.Discrete([14100000], [1])
    return source


def main():

    mesh_filter = make_mesh_filter()
    tally = make_mesh_tally(mesh_filter)
    model.tallies = [tally]

    #model=make_mesh_vtk(model)
    #model.export_to_model_xml("model_with_tally.xml")
    
    settings= define_settings()
    model.settings=settings

    source = define_source()
    model.settings.source = source
    
    model.export_to_model_xml("model_with_mesh.xml")
    model.run()


if __name__ == "__main__":
    main()

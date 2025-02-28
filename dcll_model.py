import openmc
import numpy as np
import openmc.stats

class DCLLRadialBuild:
    def __init__(self, model_path="model.xml"):
        self.model = openmc.Model.from_model_xml(model_path)
        self.mesh_filter = None

    def make_mesh_filter(self):
        """
        Creates a cylindrical structured mesh for toroidal geometry.
        """
        
        r_grid = np.linspace(0, 1200, 200)
        z_grid = np.linspace(-300, 300, 200)
        phi_grid = np.linspace(0, 2 * np.pi)

        mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=1
        )

        self.mesh_filter = openmc.MeshFilter(mesh)

        return self.mesh_filter


    def make_mesh_tally(self):
        """
        Creates a tally for heating and tritium production.
        """
        if self.mesh_filter is None:
            raise ValueError("Mesh filter must be created before the tally.")

        tally = openmc.Tally()
        tally.filters = [self.mesh_filter]
        tally.scores = ["heating", "H3-production"]
        self.model.tallies = [tally]


    def make_mesh_vtk(self):
        """
        Generates a VTK file for visualizing the mesh in Paraview.
        """
        statepoint = self.model.run()
        with openmc.StatePoint(statepoint) as sp:
            meshes = sp.meshes
        meshes[1].write_data_to_vtk(filename="test.vtk")

    def define_settings(self):
        """
        Defines OpenMC simulation settings.
        """
        settings=openmc.Settings()
        settings.particles = 100000
        settings.batches = 10
        settings.run_mode = "fixed source"
        self.model.settings = settings

    def define_source(self):
        """
        Defines a DT neutron source as a ring at the plasma center.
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
        self.model.settings.source = source

    def setup_simulation(self):
        self.make_mesh_filter()
        self.make_mesh_tally()
        self.define_settings()
        self.define_source()

def main():
    """
    Prepares and runs the OpenMC simulation.
    """
    model = DCLLRadialBuild()
    model.setup_simulation()
    model.model.export_to_model_xml("model_with_mesh.xml")
    model.model.run()


if __name__ == "__main__":
    main()

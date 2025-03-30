import openmc
import numpy as np
import openmc.stats
import os

class DCLLRadialBuild:
    def __init__(self, model_path="model.xml"):
        self.model = openmc.Model.from_model_xml(model_path)
        self.mesh_filter = None

    def make_mesh_filter(self):
        """
        Creates a cylindrical structured mesh for toroidal geometry.
        """
        
        r_grid = np.linspace(0, 1200, 99)
        z_grid = np.linspace(-300, 300, 99)
        phi_grid = np.linspace(0, 2 * np.pi)

        mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=1
        )

        self.mesh_filter = openmc.MeshFilter(mesh)

        return self.mesh_filter
    
    def make_flux_mesh_filter(self):
        r_grid = np.linspace(0, 1200, 199)
        z_grid = np.linspace(-0.5, 0.5, 2)
        phi_grid = np.linspace(0, 2 * np.pi)

        flux_mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=2
        )

        self.flux_filter = openmc.MeshFilter(flux_mesh)

        return self.flux_filter
    
    def make_outboard_breeder_mesh_filter(self):
        cells=self.model.geometry.get_all_cells()
        target_cell_name = "breeder"
        breeder = None
        for cell in cells.values():
            if cell.name == target_cell_name:
                breeder = cell
                break
        minor_radii = []
        if breeder:
            region = breeder.region
            surfaces = region.get_surfaces()
            for surface_id, surface in surfaces.items():
                coefficients = surface.coefficients
                major_radius = coefficients.get("a")
                minor_radius = coefficients.get("b")
                minor_radii.append(minor_radius)

        lower_bound=major_radius+min(minor_radii)
        upper_bound=major_radius+max(minor_radii)
    
        r_grid = np.linspace(lower_bound, upper_bound, 10)
        z_grid = np.linspace(-0.5, 0.5, 2)
        phi_grid = np.linspace(0, 2 * np.pi)

        flux_mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=3
        )

        self.outboard_breeder_filter = openmc.MeshFilter(flux_mesh)

        return self.outboard_breeder_filter
    
    def make_inboard_breeder_mesh_filter(self):
        cells=self.model.geometry.get_all_cells()
        target_cell_name = "breeder"
        breeder = None
        for cell in cells.values():
            if cell.name == target_cell_name:
                breeder = cell
                break
        minor_radii = []
        if breeder:
            region = breeder.region
            surfaces = region.get_surfaces()
            for surface_id, surface in surfaces.items():
                coefficients = surface.coefficients
                major_radius = coefficients.get("a")
                minor_radius = coefficients.get("b")
                minor_radii.append(minor_radius)

        lower_bound=major_radius-max(minor_radii)
        upper_bound=major_radius-min(minor_radii)

        r_grid = np.linspace(lower_bound, upper_bound, 10)
        z_grid = np.linspace(-0.5, 0.5, 2)
        phi_grid = np.linspace(0, 2 * np.pi)

        flux_mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=4
        )

        self.inboard_breeder_filter = openmc.MeshFilter(flux_mesh)

        return self.inboard_breeder_filter

    def make_breeder_cell_filter(self):
        self.cell_filter=openmc.CellFilter(5)

        return self.cell_filter

    def make_tallies(self):
        """
        Creates a tally for heating and tritium production.
        """
        if self.mesh_filter is None:
            raise ValueError("Mesh filter must be created before the tally.")

        mesh_tally = openmc.Tally(tally_id=1)
        mesh_tally.filters = [self.mesh_filter]
        mesh_tally.scores = ["heating", "H3-production"]

        flux_tally= openmc.Tally(tally_id=2)
        flux_tally.filters = [self.flux_filter]
        flux_tally.scores = ["flux", "H3-production"]

        #cell_tally= openmc.Tally()
        #cell_tally.filters = [self.cell_filter]
        #cell_tally.scores = ['H3-production']

        outboard_breeder_tally = openmc.Tally(tally_id=3)
        outboard_breeder_tally.filters = [self.outboard_breeder_filter]
        outboard_breeder_tally.scores = ["flux", "H3-production"]

        inboard_breeder_tally = openmc.Tally(tally_id=4)
        inboard_breeder_tally.filters = [self.inboard_breeder_filter]
        inboard_breeder_tally.scores = ["flux", "H3-production"]

        self.model.tallies = [mesh_tally, flux_tally, outboard_breeder_tally, inboard_breeder_tally]

        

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

def main():
    """
    Prepares and runs the OpenMC simulation.
    """
    if os.path.exists('statepoint.10.h5'):
        os.remove('statepoint.10.h5')
    
    model = DCLLRadialBuild()
    model.make_mesh_filter()
    #model.make_breeder_cell_filter()
    model.make_flux_mesh_filter()
    model.make_outboard_breeder_mesh_filter()
    model.make_inboard_breeder_mesh_filter()
    model.make_tallies()
    model.define_settings()
    model.define_source()
    model.model.export_to_model_xml("model_full.xml")
    model.model.run()


if __name__ == "__main__":
    main()

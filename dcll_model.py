import openmc
import numpy as np
import openmc.mgxs
import openmc.stats
import os
import dcll_radial_build


class DCLLRadialBuild:
    def __init__(self, model_path):
        self.model = openmc.Model.from_model_xml(model_path)
        self.mesh_filter = None
        self.tally_list = self.model.tallies

    def make_mesh_tally(self):
        """
        Creates a cylindrical structured mesh for toroidal geometry.

        Mesh tally object appended to tally_list.
        """

        r_grid = np.linspace(0, 1200, 99)
        z_grid = np.linspace(-300, 300, 99)
        phi_grid = np.linspace(0, 2 * np.pi)

        mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=1
        )

        self.mesh_filter = openmc.MeshFilter(mesh)

        mesh_tally = openmc.Tally(name="full mesh tally")
        mesh_tally.filters = [self.mesh_filter]
        mesh_tally.scores = ["heating", "H3-production"]
        self.tally_list.append(mesh_tally)

    def make_flux_mesh_tally(self):
        """
        Creates a thin cylindrical structured mesh for toroidal geometry.
        For looking at radial distributions at z=0 (center)
        """
        r_grid = np.linspace(0, 1200, 199)
        z_grid = np.linspace(-0.5, 0.5, 2)
        phi_grid = np.linspace(0, 2 * np.pi)

        flux_mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=2
        )

        self.flux_filter = openmc.MeshFilter(flux_mesh)
        self.energy_filter = openmc.EnergyFilter([0, 0.1e6, 1.0e6, 14.2e6])
        flux_tally = openmc.Tally(name="neutron energy tally")
        flux_tally.filters = [self.flux_filter, self.energy_filter]
        flux_tally.scores = ["flux"]
        self.tally_list.append(flux_tally)

    def make_outboard_breeder_mesh_tally(self):
        """
        Creates thin structured cylindrical mesh at z=0 with edges that line up with the
        inner and outer radius of the outboard breeder.

        Includes VITAMIN-J-175 energy bins.

        Mesh tally object appended to tally_list.
        """
        cells = self.model.geometry.get_all_cells()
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

        lower_bound = major_radius + min(minor_radii)
        upper_bound = major_radius + max(minor_radii)

        r_grid = np.linspace(lower_bound, upper_bound, 10)
        z_grid = np.linspace(-0.5, 0.5, 2)
        phi_grid = np.linspace(0, 2 * np.pi)

        flux_mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=3
        )

        self.outboard_breeder_filter = openmc.MeshFilter(flux_mesh)

        outboard_breeder_tally = openmc.Tally(name="outboard mesh tally")
        energy_bins = openmc.mgxs.GROUP_STRUCTURES["VITAMIN-J-175"]
        energy_filter = openmc.EnergyFilter(energy_bins)
        outboard_breeder_tally.filters = [
            self.outboard_breeder_filter,
            energy_filter,
        ]
        outboard_breeder_tally.scores = ["flux", "H3-production"]

        self.tally_list.append(outboard_breeder_tally)

    def make_inboard_breeder_mesh_tally(self):
        """
        Creates thin structured cylindrical mesh at z=0 with edges that line up with the
        inner and outer radius of the inboard breeder.

        Mesh tally object appended to tally_list.
        """
        cells = self.model.geometry.get_all_cells()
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

        lower_bound = major_radius - max(minor_radii)
        upper_bound = major_radius - min(minor_radii)

        r_grid = np.linspace(lower_bound, upper_bound, 10)
        z_grid = np.linspace(-0.5, 0.5, 2)
        phi_grid = np.linspace(0, 2 * np.pi)

        flux_mesh = openmc.CylindricalMesh(
            r_grid=r_grid, z_grid=z_grid, phi_grid=phi_grid, mesh_id=4
        )

        self.inboard_breeder_filter = openmc.MeshFilter(flux_mesh)

        inboard_breeder_tally = openmc.Tally(name="inboard mesh tally")
        inboard_breeder_tally.filters = [self.inboard_breeder_filter]
        inboard_breeder_tally.scores = ["flux", "H3-production"]
        self.tally_list.append(inboard_breeder_tally)

    def make_tallies(self):
        """
        Adds tallies to OpenMC model from the tally_list created by previous functions.
        """
        self.model.tallies = self.tally_list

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
        settings = openmc.Settings()
        settings.particles = 100000
        settings.batches = 1000
        settings.run_mode = "fixed source"
        self.model.settings = settings

    def define_source(self):
        """
        Defines a DT neutron source as a ring at the plasma center.
        """
        source = openmc.IndependentSource()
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
    Prepares and runs the OpenMC simulation and renames the newest statepoint
    to statepointPb157LiNat.<batch>.h5 (with a timestamp suffix if needed).
    """
    import os, glob, re, datetime

    # ---- Build model & settings ----
    model = DCLLRadialBuild("model.xml")
    model.make_mesh_tally()
    model.make_flux_mesh_tally()
    model.make_outboard_breeder_mesh_tally()
    model.make_inboard_breeder_mesh_tally()
    model.make_tallies()
    model.define_settings()
    model.define_source()

    # ---- Run transport (MPI 3 ranks; 1 OpenMP thread per rank is set via env) ----
    model.model.run(mpi_args=["mpiexec", "-n", "3"])
    # If you want single-rank runs sometimes, comment the line above and use:
    # model.model.run()

    # ---- Post-run: find newest statepoint and rename consistently ----
    candidates = glob.glob("statepoint.*.h5")
    if not candidates:
        raise RuntimeError("No statepoint.*.h5 found — did OpenMC finish?")

    def batch_num(fn: str) -> int:
        m = re.search(r"statepoint\.(\d+)\.h5$", os.path.basename(fn))
        return int(m.group(1)) if m else -1

    # Prefer the highest batch number; break ties by most-recent mtime
    latest = max(candidates, key=lambda f: (batch_num(f), os.path.getmtime(f)))
    m = re.search(r"statepoint\.(\d+)\.h5$", os.path.basename(latest))
    batch = m.group(1) if m else "unknown"

    dst = f"statepointPb157LiNat.{batch}.h5"
    if os.path.exists(dst):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = f"statepointPb157LiNat.{batch}.{ts}.h5"

    os.replace(latest, dst)
    print(f"[post] Renamed {latest} -> {dst}")



if __name__ == "__main__":
    main()

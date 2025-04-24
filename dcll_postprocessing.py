import openmc
import numpy as np
import matplotlib.pyplot as plt


def make_mesh_to_vtk(statepoint_file, tally_name, filename):
    tally = statepoint_file.get_tally(name=tally_name)
    mesh = tally.filters[0].mesh
    scores = tally.scores
    datasets = {}
    for score in scores:
        slice = tally.get_slice(scores=[score])
        data = slice.mean.reshape(*mesh.dimension)
        datasets[score] = data
    mesh.write_data_to_vtk(
        filename=filename, datasets=datasets, volume_normalization=True
    )


def estimate_source_stength_from_fw(statepoint):
    model = openmc.Model.from_model_xml("model.xml")
    cells = model.geometry.get_all_cells()

    for cell in cells.values():
        if cell.name == "fw":
            region = cell.region
            surfaces = region.get_surfaces()
            minor_radii = []
            for surface_id, surface in surfaces.items():
                coefficients = surface.coefficients
                major_radius = coefficients.get("a")
                minor_radius = coefficients.get("c")
                minor_radii.append(minor_radius)

    inner_surface = min(minor_radii) / 100  # meters
    major_radius = major_radius / 100  # meters
    fw_area = 4 * np.pi**2 * major_radius * inner_surface  # m^2
    target_power = (
        1.5 * 10**6 * fw_area
    )  # Watts from target neutron wall loading
    tally = statepoint.get_tally(name="fw heating")
    fw_heating = tally.mean[0][0][0]  # eV/neutron
    fw_heating = fw_heating * 10**-6  # Mev/neutron
    conversion = 1.602 * 10**-13  # J/MeV
    fw_heating = fw_heating * conversion  # J/neutron

    source_strength = target_power / fw_heating  # neutrons/sec

    return source_strength


def get_reshaped_data(statepoint, tally_name, source_strength):
    tally = statepoint.get_tally(name=tally_name)
    scores = tally.scores
    mesh = tally.filters[0].mesh
    reshaped_data = {}
    std_dev = {}
    volumes = mesh.volumes.reshape(mesh.dimension)
    for score in scores:
        slice = tally.get_slice(scores=[score])
        data = slice.get_reshaped_data(expand_dims=True)
        std_dev_data = slice.get_reshaped_data(
            value="std_dev", expand_dims=True
        )
        if len(tally.filters) == 2:
            data = data.sum(axis=3)
            std_dev_data = std_dev_data.sum(axis=3)

    data = data.squeeze(axis=(3, 4))
    std_dev_data = std_dev_data.squeeze(axis=(3, 4))

    reshaped_data[score] = data / volumes * source_strength
    std_dev[score] = std_dev_data / volumes * source_strength

    return reshaped_data, std_dev, mesh


def get_energy_spectrum_with_lethargy(statepoint, tally_name):
    tally = statepoint.get_tally(name=tally_name)
    energy_filter = tally.find_filter(openmc.EnergyFilter)
    energy_tuples = energy_filter.bins  # List of (E_low, E_high)
    energy_bins = np.array(
        [t[0] for t in energy_tuples] + [energy_tuples[-1][1]]
    )

    E_ref = 14.1e6

    lethargy_edges = np.log(E_ref / energy_bins[::-1])
    lethargy_widths = np.diff(lethargy_edges)

    mean = tally.get_reshaped_data("mean")
    energy = mean[:, :, 0, 0]
    reshaped_energy = energy.reshape(
        (9, 49, 1, 175)
    )  # shape: (r, z, 1, energy)

    # Inner mesh: radial index 0
    inner_spectrum = reshaped_energy[0, :, 0, :]
    inner_spectrum = inner_spectrum.mean(axis=0)

    # Outer mesh: radial index -1
    outer_spectrum = reshaped_energy[-1, :, 0, :]
    outer_spectrum = outer_spectrum.mean(axis=0)

    # Normalize by lethargy width
    flux_inner = inner_spectrum / lethargy_widths
    flux_outer = outer_spectrum / lethargy_widths

    # Normalize to compare shape only
    flux_inner /= np.sum(flux_inner)
    flux_outer /= np.sum(flux_outer)

    return flux_inner, flux_outer, energy_bins

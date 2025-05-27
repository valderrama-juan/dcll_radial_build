import openmc
import numpy as np


def make_mesh_to_vtk(statepoint_file, tally_name, filename):
    """
    Extracts mesh tally data from a statepoint file and writes it to a VTK file
    for visualization.

    It reshapes the tally data according to the mesh dimensions and writes
    each score (e.g., 'flux', 'heating') as a separate dataset in the VTK file.
    Data is volume-normalized by default.

    Aruguments:
        statepoint_file (openmc.StatePoint) : The loaded OpenMC statepoint object
            containing tally results.

        tally_name (str) : The name of the mesh tally to extract.

        filename (str) : Path to the output VTK file.
    """
    tally = statepoint_file.get_tally(name=tally_name)
    mesh = tally.find_filter(openmc.MeshFilter).mesh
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
    """
    Estimates the neutron source strength (neutrons/second) based on the heating
    of the first wall and a target neutron wall loading (NWL).

    Assumes the geometry is defined in 'model.xml' and includes a cell named "fw".
    The first wall is modeled using toroidal surfaces (ZTorus), from which
    the major and minor radii are extracted to compute the surface area.
    Target NWL is assumed to be 1.5 MW/m^2.
    Converts the heating tally (eV/neutron) to J/neutron using a fixed conversion factor.

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results,
            specifically the 'fw heating' tally representing energy deposition in the first wall.

    Returns:
        source_strength (float) : Estimated neutron source strength in neutrons per second.
    """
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


def get_reshaped_data_and_std_dev(statepoint, tally_name, source_strength):
    """
    Estimates the neutron source strength (neutrons/second) based on the heating
    of the first wall and a target neutron wall loading (NWL).

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results

        tally_name (str) : The name of the mesh tally to extract.

        source_strength (float) : Estimated neutron source strength in neutrons per second,
            found from estimate_source_strength_from_fw

    Returns:
        reshaped_data (dict) : Dictionary mapping each tally score (e.g., 'flux', 'heating')
            to a 3D NumPy array representing the spatial distribution of that score across the mesh,
            normalized by volume and source strength, with standard deviaiton
            Example:{
                        'flux': {
                            'mean': flux_array,
                            'std_dev': flux_std_array
                        },
                        'heating': {
                            'mean': heating_array,
                            'std_dev': heating_std_array
                        }
                    }


        mesh (openmc.RegularMesh) : The OpenMC mesh object corresponding to the tally given as an argument
    """
    tally = statepoint.get_tally(name=tally_name)
    scores = tally.scores
    mesh = tally.find_filter(openmc.MeshFilter).mesh
    reshaped_mean = {}
    reshaped_std_dev = {}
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

        reshaped_mean[score] = data / volumes * source_strength
        reshaped_std_dev[score] = std_dev_data / volumes * source_strength

    reshaped_data = {}

    for score in scores:
        reshaped_data[score] = {
            "mean": reshaped_mean[score],
            "std_dev": reshaped_std_dev[score],
        }

    return reshaped_data, mesh


def get_radial_distribution(statepoint, tally_name, score, source_strength):
    """
    Calls get_reshaped_data and calculates radial distribution of tally results for a given
    score, summed over phi (toroidal) angles

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results

        tally_name (str) : The name of the mesh tally to extract.

        score (str) : Score of interest

        source_strength (float) : Estimated neutron source strength in neutrons per second,
            found from estimate_source_strength_from_fw

    Returns:
        radial_dist (dict) : radial distribution of tally results summed over phi, with
            standard deviations and radial dimensions
    """
    reshaped_data, mesh = get_reshaped_data_and_std_dev(
        statepoint, tally_name, source_strength
    )
    z_grid = mesh.z_grid[:-1]
    z_center = int(len(z_grid) / 2)
    radial_dist_array = np.sum(
        reshaped_data[score]["mean"][:, :, z_center], axis=1
    )
    midplane_std_dev = reshaped_data[score]["std_dev"][:, :, z_center]
    std_dev = np.sqrt(np.sum(midplane_std_dev**2, axis=1))

    radial_dist = {
        "mean": radial_dist_array,
        "std_dev": std_dev,
        "r_grid": mesh.r_grid[:-1],
    }

    return radial_dist


def get_global_heating_and_tritium(statepoint, source_strength):
    """
    Calls get_reshaped_data and calculates total heating and tritium production over the whole mesh

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results

        source_strength (float) : Estimated neutron source strength in neutrons per second,
            found from estimate_source_strength_from_fw

    Returns:
        global_heating (dict) : heating tally summed over all mesh elements, mean and standard
            deviation

        global_tritium (dict) : tritium production tally summed over all mesh elements, mean and
            standard deviation
    """
    data, mesh = get_reshaped_data_and_std_dev(
        statepoint, "full mesh tally", source_strength
    )
    heating_mean = np.sum(data["heating"]["mean"])
    heating_std_dev = np.sqrt(np.sum(data["heating"]["std_dev"] ** 2))

    global_heating = {
        "mean": heating_mean,
        "std_dev": heating_std_dev,
    }

    tritium_mean = np.sum(data["(n,Xt)"]["mean"])
    tritium_std_dev = np.sqrt(np.sum(data["(n,Xt)"]["std_dev"] ** 2))

    global_tritium = {
        "mean": tritium_mean,
        "std_dev": tritium_std_dev,
    }

    return global_heating, global_tritium


def get_energy_spectrum_with_lethargy(statepoint, tally_name):
    """
    Extracts neutron energy strectra at innermost and outermost radii of a cylindrical mesh.
    Normalized by lethargy (u).

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results

        tally_name (str) : The name of the mesh tally to extract.

    Returns:
        flux_inner_dict (dict) : Flux per unit lethargy at innermost radius on the
            cylindrical mesh, with standard deviation and energy bins

        flux_outer_dict (dict) : Flux per unit lethargy at outermost radius on the
            cylindrical mesh, with standard deviation and energy bins

    """
    tally = statepoint.get_tally(name=tally_name)

    mesh = tally.find_filter(openmc.MeshFilter)
    energy_filter = tally.find_filter(openmc.EnergyFilter)
    energy_tuples = energy_filter.bins  # List of (E_low, E_high)
    energy_bins = np.array(
        [t[0] for t in energy_tuples] + [energy_tuples[-1][1]]
    )

    E_ref = 14.1e6

    lethargy_edges = np.log(E_ref / energy_bins[::-1])
    lethargy_widths = np.diff(lethargy_edges)

    mean = tally.get_reshaped_data("mean")
    std_dev = tally.get_reshaped_data("std_dev")
    energy = mean[:, :, 0, 0]
    std_dev = std_dev[:, :, 0, 0]
    reshaped_energy = energy.reshape(
        (mesh.shape[0], mesh.shape[1], mesh.shape[2], len(energy_bins) - 1)
    )  # shape: (r, z, 1, energy)

    reshaped_std_dev = std_dev.reshape(
        (mesh.shape[0], mesh.shape[1], mesh.shape[2], len(energy_bins) - 1)
    )

    # Inner mesh: radial index 0
    inner_spectrum = reshaped_energy[0, :, 0, :]
    flux_inner = inner_spectrum.mean(axis=0) / lethargy_widths
    inner_std_dev = reshaped_std_dev[0, :, 0, :]
    inner_std_dev = (
        np.sqrt(np.mean(inner_std_dev**2, axis=0)) / lethargy_widths
    )

    # Outer mesh: radial index -1
    outer_spectrum = reshaped_energy[-1, :, 0, :]
    flux_outer = outer_spectrum.mean(axis=0) / lethargy_widths
    outer_std_dev = reshaped_std_dev[-1, :, 0, :]
    outer_std_dev = (
        np.sqrt(np.mean(outer_std_dev**2, axis=0)) / lethargy_widths
    )

    flux_inner_normalized = flux_inner / np.sum(flux_inner)
    flux_outer_normalized = flux_outer / np.sum(flux_outer)

    inner_std_dev_sum = np.sqrt(np.sum(inner_std_dev**2))
    outer_std_dev_sum = np.sqrt(np.sum(outer_std_dev**2))

    inner_std_dev_normalized = flux_inner_normalized * np.sqrt(
        np.where(flux_inner > 0, (inner_std_dev / flux_inner), 0) ** 2
        + (inner_std_dev_sum / np.sum(flux_inner)) ** 2
    )

    outer_std_dev_normalized = flux_outer_normalized * np.sqrt(
        np.where(flux_outer > 0, (outer_std_dev / flux_outer), 0) ** 2
        + (outer_std_dev_sum / np.sum(flux_outer) ** 2)
    )

    flux_inner_dict = {
        "energy_bins": energy_bins,
        "mean": flux_inner_normalized,
        "std_dev": inner_std_dev_normalized,
    }

    flux_outer_dict = {
        "energy_bins": energy_bins,
        "mean": flux_outer_normalized,
        "std_dev": outer_std_dev_normalized,
    }

    return flux_inner_dict, flux_outer_dict


def get_h3_spectrum(statepoint, tally_name):
    """
    Extracts neutron energy strectra at innermost and outermost radii of a cylindrical mesh.
    Normalized by lethargy (u).

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results

        tally_name (str) : The name of the mesh tally to extract.

    Returns:
        h3_inner_dict (dict) : H3 production as a function of neutron energy at innermost radius
            on the cylindrical mesh, with standard deviation and energy bins

        he_outer_dict (dict) : H3 production as a function of neutron energy at outermost radius
            on the cylindrical mesh, with standard deviation and energy bins
    """
    tally = statepoint.get_tally(name=tally_name)

    mesh = tally.find_filter(openmc.MeshFilter)
    energy_filter = tally.find_filter(openmc.EnergyFilter)
    energy_tuples = energy_filter.bins  # List of (E_low, E_high)
    energy_bins = np.array(
        [t[0] for t in energy_tuples] + [energy_tuples[-1][1]]
    )

    mean = tally.get_reshaped_data("mean")
    std_dev = tally.get_reshaped_data("std_dev")

    energy = mean[:, :, 0, 0]
    reshaped_energy = energy.reshape(
        (mesh.shape[0], mesh.shape[1], mesh.shape[2], len(energy_bins) - 1)
    )  # shape: (r, z, 1, energy)

    reshaped_std_dev = std_dev.reshape(
        (mesh.shape[0], mesh.shape[1], mesh.shape[2], len(energy_bins) - 1)
    )

    # Inner mesh: radial index 0
    h3_inner_spectrum = reshaped_energy[0, :, 0, :]
    h3_inner = h3_inner_spectrum.mean(axis=0)
    inner_std_dev = reshaped_std_dev[0, :, 0, :]
    inner_std_dev = np.sqrt(np.mean(inner_std_dev**2, axis=0))

    # Outer mesh: radial index -1
    h3_outer_spectrum = reshaped_energy[-1, :, 0, :]
    h3_outer = h3_outer_spectrum.mean(axis=0)
    outer_std_dev = reshaped_std_dev[-1, :, 0, :]
    outer_std_dev = np.sqrt(np.mean(outer_std_dev**2, axis=0))

    h3_inner_normalized = h3_inner / np.sum(h3_inner)
    h3_outer_normalized = h3_outer / np.sum(h3_outer)

    inner_std_dev_sum = np.sqrt(np.sum(inner_std_dev**2))
    outer_std_dev_sum = np.sqrt(np.sum(outer_std_dev**2))

    inner_std_dev_normalized = h3_inner_normalized * np.sqrt(
        np.where(h3_inner > 0, (inner_std_dev / h3_inner), 0) ** 2
        + (inner_std_dev_sum / np.sum(h3_inner)) ** 2
    )

    outer_std_dev_normalized = h3_outer_normalized * np.sqrt(
        np.where(h3_outer > 0, (outer_std_dev / h3_outer), 0) ** 2
        + (outer_std_dev_sum / np.sum(h3_outer) ** 2)
    )

    h3_inner_dict = {
        "energy_bins": energy_bins,
        "mean": h3_inner_normalized,
        "std_dev": inner_std_dev_normalized,
    }

    h3_outer_dict = {
        "energy_bins": energy_bins,
        "mean": h3_outer_normalized,
        "std_dev": outer_std_dev_normalized,
    }

    # Normalize to compare shape only
    # h3_inner /= np.sum(h3_inner)
    # h3_outer /= np.sum(h3_outer)

    return h3_inner_dict, h3_outer_dict


def get_cell_tally_result(statepoint, tally_name):
    """
    Extracts cell tally results from a statepoint file. Assumes one score.

    Arguments:
        statepoint (openmc.StatePoint) : An OpenMC statepoint object containing tally results

        tally_name (str) : The name of the cell tally to extract.

    Returns:
        cell_tally_dict (dict) : Total cell tally result with standard deviation
    """
    cell_tally = statepoint.get_tally(name=tally_name)
    result = cell_tally.mean[0][0][0]
    std_dev = cell_tally.std_dev[0][0][0]

    cell_tally_dict = {"result": result, "std_dev": std_dev}
    return cell_tally_dict

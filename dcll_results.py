import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats
import pandas as pd


class DCLLResults:
    def __init__(self, statepoint_file):
        self.sp = openmc.StatePoint(statepoint_file)

    def make_mesh_to_vtk(self, tally_name, filename):
        tally = self.sp.get_tally(name=tally_name)
        mesh = tally.filters[0].mesh
        scores = tally.scores
        datasets = {}
        for score in scores:
            slice = tally.get_slice(scores=[score])
            data = slice.mean.reshape(*mesh.dimension)
            # test
            datasets[score] = data
        mesh.write_data_to_vtk(
            filename=filename, datasets=datasets, volume_normalization=True
        )

    def estimate_source_stength(self):
        fw_area = 4 * np.pi**2 * 8 * 1.192  # m^2
        target_power = 1.5 * 10**6 * fw_area  # W
        fe_heating = 0.34469961507134755  # Mev/source
        Conv = 1.602 * 10**-13  # J/MeV
        self.source_strength = target_power / (fe_heating * Conv)

    def get_reshaped_data(self, tally_name):
        tally = self.sp.get_tally(name=tally_name)
        scores = tally.scores
        mesh = tally.filters[0].mesh
        reshaped_data = {}
        std_dev = {}
        volumes = mesh.volumes.reshape(mesh.dimension)
        source_strength = 1.0226191658756033e22
        for score in scores:
            slice = tally.get_slice(scores=[score])
            data = slice.get_reshaped_data(expand_dims=True)
            std_dev_data = slice.get_reshaped_data(value="std_dev", expand_dims=True)
            if len(tally.filters) == 2:
                data = data.sum(axis=3)
                std_dev_data = std_dev_data.sum(axis=3)

            # Remove unnecessary dimensions
            data = data.squeeze(axis=(3, 4))
            std_dev_data = std_dev_data.squeeze(axis=(3, 4))

            # Normalize by volume (broadcasting)
            reshaped_data[score] = data / volumes * source_strength
            std_dev[score] = std_dev_data / volumes * source_strength

        return reshaped_data, std_dev, mesh

    def init_phi_plot(self):
        fig, ax1 = plt.subplots(figsize=(8, 6))
        ax2 = ax1.twinx()
        return fig, ax1, ax2

    def add_radial_profile_to_plot(
        self, ax, mesh, reshaped_data, std_dev, markertype, color, label
    ):
        start = 45
        end = 85
        r_grid = mesh.r_grid[:-1]
        z_grid = mesh.z_grid[:-1]
        z_center = int(len(z_grid) / 2)

        r = r_grid - r_grid[0]

        radial_sum = np.sum(reshaped_data[:, :, z_center], axis=1)
        midplane_unc = std_dev[:, :, z_center]
        unc = np.sqrt(np.sum(midplane_unc**2, axis=1))
        """
        r_grid = r_grid[start:end]
        radial_sum = radial_sum[start:end]
        unc = unc[start:end]
        """
        ax.errorbar(
            r,
            radial_sum,
            yerr=unc,
            fmt=markertype,
            label=label,
            color=color,
            ecolor="black",
            capsize=4,
            markersize=4,
            lw=1,
        )
        ax.set_xlabel("Depth in Outboard Breeder (cm)")
        # ax.grid(True)

    def finalize_dual_axis_plot(self, fig, ax1, ax2, ylabel1, ylabel2, filename):
        ax1.set_ylabel(ylabel1, color="black")
        ax1.tick_params(axis="y", labelcolor="black", labelsize=12)

        if ax2 is not None:
            ax2.set_ylabel(ylabel2, color="black")
            ax2.tick_params(axis="y", labelcolor="black", labelsize=12)
            ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

        fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.94))

        fig.tight_layout()
        plt.savefig(filename)
        plt.show()
        # plt.close(fig)

    def get_cell_tally_tbr(self, tally_name):
        cell_tally = self.sp.get_tally(name=tally_name)
        tbr = cell_tally.mean[0][0][0]
        tbr_unc = cell_tally.std_dev[0][0][0]
        print(tbr_unc / tbr)
        print(f"TBR (cell) = {tbr} ± {tbr_unc}")

    def calculate_total_ratio(
        self, heating_data, tritium_data, heating_std_dev, tritium_std_dev
    ):
        total_heating = np.sum(heating_data)
        total_tritium = np.sum(tritium_data)

        total_heating_unc = np.sqrt(np.sum(heating_std_dev**2))
        total_tritium_unc = np.sqrt(np.sum(tritium_std_dev**2))

        ratio = total_heating / total_tritium

        ratio_uncertainty = ratio * np.sqrt(
            (total_heating_unc / total_heating) ** 2
            + (total_tritium_unc / total_tritium) ** 2
        )
        print(ratio_uncertainty / ratio)
        print(f"ratio = {ratio} ± {ratio_uncertainty}")
        return ratio, ratio_uncertainty

    def calculate_tbr(self, tritium_data, tritium_std_dev):
        tbr = np.sum(tritium_data)
        tbr_unc = np.sqrt(np.sum(tritium_std_dev**2))
        print(f"TBR (mesh) = {tbr} ± {tbr_unc}")

    def plot_heating_vs_tritium(results_list, labels, filename):
        fig, ax1, ax2 = results_list[0].init_phi_plot()

        for results, label in zip(results_list, labels):
            reshaped_data, std_dev, mesh = results.get_reshaped_data("full mesh tally")

            results.add_radial_profile_to_plot(
                ax1,
                mesh,
                reshaped_data["heating"],
                std_dev["heating"],
                markertype="-o",
                color="red" if "90" in label else "orange",  # or customize
                label=f"{label} Heating",
            )

            results.add_radial_profile_to_plot(
                ax2,
                mesh,
                reshaped_data["(n,Xt)"],
                std_dev["(n,Xt)"],
                markertype="-s",
                color="blue" if "90" in label else "green",  # or customize
                label=f"{label} Tritium",
            )

        results_list[0].finalize_dual_axis_plot(
            fig,
            ax1,
            ax2,
            ylabel1="Heating (eV/cm²/source)",
            ylabel2="Tritium Production (reactions/source)",
            filename=filename,
        )

    def get_flux_at_point(self, results, results_std_dev, mesh, point):
        z_grid = mesh.z_grid[:-1]
        z_center = int(len(z_grid) / 2)

        radial_sum = np.sum(results["flux"][:, :, z_center], axis=1)
        midplane_unc = results_std_dev["flux"][:, :, z_center]
        unc = np.sqrt(np.sum(midplane_unc**2, axis=1))

        flux = radial_sum[point]
        std_dev = unc[point]
        return flux, std_dev

    def get_t_at_point(self, results, results_std_dev, mesh, point):
        z_grid = mesh.z_grid[:-1]
        z_center = int(len(z_grid) / 2)

        radial_sum = np.sum(results["(n,Xt)"][:, :, z_center], axis=1)
        midplane_unc = results_std_dev["(n,Xt)"][:, :, z_center]
        unc = np.sqrt(np.sum(midplane_unc**2, axis=1))

        tritium = radial_sum[point]
        std_dev = unc[point]
        return tritium, std_dev

    def get_energy_spectrum_at_inner(self, tally_name):
        """Extract energy spectrum at a specific mesh point.

        Args:
            tally_name (str): Name of the tally containing energy bins.
            point_coords (tuple): (r_idx, z_idx) location in the mesh.

        Returns:
            energy_bins (np.array): Midpoints of the energy bins.
            spectrum (np.array): Neutron flux per energy bin at the specified point.
        """

        # suggestion: make this an argument
        mesh_index = (1, 1, 1)

        tally = self.sp.get_tally(name=tally_name)

        mesh_filter = tally.find_filter(openmc.MeshFilter)
        energy_filter = tally.find_filter(openmc.EnergyFilter)

        if not mesh_filter or not energy_filter:
            raise ValueError("Tally must have both a mesh and an energy filter.")
        mean = tally.get_reshaped_data("mean")
        energy = mean[:, :, 0, 0]
        reshaped_energy = energy.reshape((9, 49, 1, 175))
        data = reshaped_energy[0, :, 0, :]
        data = data.mean(axis=0)
        energy_bins = np.mean(energy_filter.bins, axis=1)

        return data, energy_bins

    def get_energy_spectrum_at_outer(self, tally_name):
        """Extract energy spectrum at a specific mesh point.

        Args:
            tally_name (str): Name of the tally containing energy bins.
            point_coords (tuple): (r_idx, z_idx) location in the mesh.

        Returns:
            energy_bins (np.array): Midpoints of the energy bins.
            spectrum (np.array): Neutron flux per energy bin at the specified point.
        """

        # suggestion: make this an argument
        mesh_index = (1, 1, 1)

        tally = self.sp.get_tally(name=tally_name)

        mesh_filter = tally.find_filter(openmc.MeshFilter)
        energy_filter = tally.find_filter(openmc.EnergyFilter)

        if not mesh_filter or not energy_filter:
            raise ValueError("Tally must have both a mesh and an energy filter.")
        mean = tally.get_reshaped_data("mean")
        energy = mean[:, :, 0, 0]
        reshaped_energy = energy.reshape((9, 49, 1, 175))
        data = reshaped_energy[-1, :, 0, :]
        data = data.mean(axis=0)

        return data

    def get_energy_spectrum_with_lethargy(self, tally_name, E_ref=14.1e6):
        """
        Extracts the lethargy spectrum (flux per unit lethargy) at the inner and outer mesh locations.

        Args:
            tally_name (str): Name of tally with energy bins.
            E_ref (float): Reference energy for lethargy computation (in eV).

        Returns:
            dict: Dictionary with lethargy midpoints and flux spectra for inner and outer mesh regions.
        """

        # Get tally and filters
        tally = self.sp.get_tally(name=tally_name)
        mesh_filter = tally.find_filter(openmc.MeshFilter)
        energy_filter = tally.find_filter(openmc.EnergyFilter)
        energy_tuples = energy_filter.bins  # List of (E_low, E_high)
        energy_bins = np.array([t[0] for t in energy_tuples] + [energy_tuples[-1][1]])

        if not mesh_filter or not energy_filter:
            raise ValueError("Tally must have both mesh and energy filters.")

        # Get energy bin edges and compute lethargy
        # shape: (N+1,)
        energy_mids = 0.5 * (energy_bins[:-1] + energy_bins[1:])  # midpoints
        lethargy_edges = np.log(E_ref / energy_bins[::-1])
        lethargy_widths = np.diff(lethargy_edges)
        lethargy_mid = 0.5 * (lethargy_edges[:-1] + lethargy_edges[1:])

        # Extract tally mean data and reshape
        mean = tally.get_reshaped_data("mean")  # (N_mesh, N_energy)
        energy = mean[:, :, 0, 0]
        reshaped_energy = energy.reshape((9, 49, 1, 175))  # shape: (r, z, 1, energy)

        # Inner mesh: radial index 0
        inner_spectrum = reshaped_energy[0, :, 0, :]
        inner_spectrum = inner_spectrum.mean(axis=0)

        # Outer mesh: radial index -1 (or 8)
        outer_spectrum = reshaped_energy[-1, :, 0, :]
        outer_spectrum = outer_spectrum.mean(axis=0)

        # Normalize by lethargy width
        flux_inner = inner_spectrum / lethargy_widths
        flux_outer = outer_spectrum / lethargy_widths

        # Normalize to compare shape only
        flux_inner /= np.sum(flux_inner)
        flux_outer /= np.sum(flux_outer)

        energy_mids = energy_mids

        # Plot
        plt.figure(figsize=(8, 6))
        plt.stairs(flux_inner, energy_bins, label="Innermost Point", color="red")
        plt.stairs(flux_outer, energy_bins, label="Outermost Point", color="blue")
        plt.xlabel("Energy (eV)")
        plt.ylabel("Flux per Unit Lethargy (a.u.)")
        plt.yscale("log")
        plt.xscale("log")
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.show()
        plt.savefig("energy_spectra.png")


def main():

    resultsLi90 = DCLLResults("statepointPb157Li90.10.h5")
    resultsLinat = DCLLResults("statepointPb157Linat.10.h5")
    resultsLi30 = DCLLResults("statepointPb157Li30.10.h5")
    resultsLi60 = DCLLResults("statepointPb157Li60.10.h5")
    results90E = DCLLResults("statepointPb157Li90NeutronEnergy.10.h5")
    resultsLi90.estimate_source_stength()
    plt.rcParams["axes.labelsize"] = 22  # Set x and y labels font size
    plt.rcParams["axes.titlesize"] = 24  # Set title font size
    plt.rcParams["legend.fontsize"] = 18  # Set legend font size
    """
    results.make_mesh_to_vtk("full mesh tally", "heating_v_Tmesh.vtk")
    results.make_mesh_to_vtk(
        "outboard mesh tally", "outboard_flux_v_Tmesh.vtk"
    )
    results.make_mesh_to_vtk("inboard mesh tally", "inboard_flux_v_Tmesh.vtk")
    """
    full_mesh_results90, full_mesh_std_dev90, full_mesh = resultsLi90.get_reshaped_data(
        "full mesh tally"
    )
    full_mesh_results_nat, full_mesh_std_dev_nat, full_mesh_nat = (
        resultsLinat.get_reshaped_data("full mesh tally")
    )
    full_mesh_results60, full_mesh_std_dev60, full_mesh30 = (
        resultsLi60.get_reshaped_data("full mesh tally")
    )
    full_mesh_results30, full_mesh_std_dev30, full_mesh30 = (
        resultsLi30.get_reshaped_data("full mesh tally")
    )

    outboard_results90, outboard_std_dev90, outboard_mesh = (
        resultsLi90.get_reshaped_data("outboard mesh tally")
    )

    outboard_results_nat, outboard_std_dev_nat, outboard_mesh_nat = (
        resultsLinat.get_reshaped_data("outboard mesh tally")
    )

    outboard_results30, outboard_std_dev30, outboard_mesh30 = (
        resultsLi30.get_reshaped_data("outboard mesh tally")
    )

    outboard_results60, outboard_std_dev60, outboard_mesh60 = (
        resultsLi60.get_reshaped_data("outboard mesh tally")
    )

    inboard_results, inboard_std_dev, inboard_mesh = resultsLi90.get_reshaped_data(
        "inboard mesh tally"
    )

    inboard_results, inboard_std_dev, inboard_mesh = resultsLi90.get_reshaped_data(
        "inboard mesh tally"
    )

    flux_results, flux_std_dev, flux_mesh = results90E.get_reshaped_data(
        "neutron energy tally"
    )
    """
    fig6, ax7, ax8 = results90E.init_phi_plot()
    results90E.add_radial_profile_to_plot(
        ax7,
        flux_mesh,
        flux_results["flux"],
        flux_std_dev["flux"],
        markertype="-",
        color="b",
        label="Flux",
    )
    results90E.finalize_dual_axis_plot(
        fig6, ax7, ax2=None, ylabel1="Flux", ylabel2=None, filename="flux.png"
    )

    spectrum1, energy_bins = results90E.get_energy_spectrum_at_inner(
        "outboard mesh tally"
    )
    spectrum2 = results90E.get_energy_spectrum_at_outer("outboard mesh tally")

    """
    results90E.get_energy_spectrum_with_lethargy("outboard mesh tally")

    # bin_edges = energy_bins.flatten()
    # bin_edges = np.unique(bin_edges)

    # spectrum_step1 = np.repeat(spectrum1, 2)
    # spectrum_step2 = np.repeat(spectrum2, 2)

    # energy_step = np.repeat(bin_edges[1:], 2)
    # energy_step = np.insert(energy_step, 0, bin_edges[0])
    """
    plt.figure()
    plt.plot(
        energy_bins,
        spectrum1 / sum(spectrum1),
        color="blue",
        label="Innermost",
    )
    plt.plot(
        energy_bins,
        spectrum2 / sum(spectrum2),
        color="red",
        label="Outermost",
    )
    plt.xlabel("Energy (eV)")
    plt.xscale("log")
    plt.ylabel("Flux (n/cm²/source/eV)")
    plt.legend()
    plt.title("Neutron Energy Spectra at Two Points")
    plt.tight_layout()
    plt.savefig("energy_spectra_comparison.png")
    plt.show()
    """
    ####### FULL MESH ########

    fig, ax1, ax2 = resultsLi90.init_phi_plot()
    resultsLi90.add_radial_profile_to_plot(
        ax1,
        full_mesh,
        full_mesh_results90["heating"] * 10**-6,
        full_mesh_std_dev90["heating"] * 10**-6,
        markertype="-o",
        color="orange",
        label="Heating",
    )
    resultsLi90.add_radial_profile_to_plot(
        ax2,
        full_mesh,
        full_mesh_results90["(n,Xt)"],
        full_mesh_std_dev90["(n,Xt)"],
        markertype="-o",
        color="b",
        label="Tritium Production",
    )
    resultsLi90.finalize_dual_axis_plot(
        fig,
        ax1,
        ax2,
        ylabel1="Heating (MeV/cm$^3$/s)",
        ylabel2="Tritium Production (reactions/cm$^3$/s)",
        filename="heating_vs_tbr.png",
    )

    resultsLi90.get_cell_tally_tbr("breeder H3-production")

    ######## Out #######
    plt.close("all")
    z_grid = outboard_mesh.z_grid[:-1]
    z_center = int(len(z_grid) / 2)

    T90 = np.sum(outboard_results90["(n,Xt)"][:, :, z_center], axis=1)
    Flux90 = np.sum(outboard_results90["flux"][:, :, z_center], axis=1)
    Tnat = np.sum(outboard_results_nat["(n,Xt)"][:, :, z_center], axis=1)
    Fluxnat = np.sum(outboard_results_nat["flux"][:, :, z_center], axis=1)

    midplane_uncT90 = outboard_std_dev90["(n,Xt)"][:, :, z_center]
    uncT90 = np.sqrt(np.sum(midplane_uncT90**2, axis=1))

    midplane_uncFlux90 = outboard_std_dev90["flux"][:, :, z_center]
    uncFlux90 = np.sqrt(np.sum(midplane_uncFlux90**2, axis=1))

    midplane_uncTnat = outboard_std_dev_nat["(n,Xt)"][:, :, z_center]
    uncTnat = np.sqrt(np.sum(midplane_uncTnat**2, axis=1))

    midplane_uncFluxnat = outboard_std_dev_nat["flux"][:, :, z_center]
    uncFluxnat = np.sqrt(np.sum(midplane_uncFluxnat**2, axis=1))

    fraction90 = T90 / Flux90
    fractionnat = Tnat / Fluxnat

    uncFraction90 = fraction90 * np.sqrt(
        (uncT90 / T90) ** 2 + (uncFlux90 / Flux90) ** 2
    )
    uncFractionnat = fractionnat * np.sqrt(
        (uncTnat / Tnat) ** 2 + (uncFluxnat / Fluxnat) ** 2
    )

    r_grid = outboard_mesh.r_grid[:-1]
    r = r_grid - r_grid[0]

    plt.figure(figsize=(8, 6))
    plt.errorbar(
        r,
        fraction90,
        yerr=uncFraction90,
        fmt="o",
        ecolor="black",
        capsize=5,
        label="90% Enriched",
        color="purple",
        markersize=5,
    )
    plt.errorbar(
        r,
        fractionnat,
        yerr=uncFractionnat,
        fmt="o",
        ecolor="black",
        capsize=5,
        label="Natural Lithium",
        color="green",
        markersize=5,
    )
    print(r)
    print(fraction90)
    print(fractionnat)
    plt.ylabel("Ratio of Tritium Production to Neutron Flux \n (1/cm)")
    plt.xlabel("Depth in Outboard Breeder(cm)")
    plt.savefig("t_flux.png")
    plt.legend()
    plt.show()
    plt.tight_layout()
    plt.savefig("t_flux.png")

    resultsLi90.add_radial_profile_to_plot

    fig2, ax1, ax2 = resultsLi90.init_phi_plot()
    resultsLi90.add_radial_profile_to_plot(
        ax1,
        outboard_mesh,
        outboard_results90["flux"],
        outboard_std_dev90["flux"],
        markertype="--",
        color="r",
        label="Neutron Flux 90% Enriched",
    )
    resultsLi90.add_radial_profile_to_plot(
        ax2,
        outboard_mesh,
        outboard_results90["(n,Xt)"],
        outboard_std_dev90["(n,Xt)"],
        markertype="--",
        color="b",
        label="Tritium Production 90% Enriched",
    )
    resultsLinat.add_radial_profile_to_plot(
        ax1,
        outboard_mesh,
        outboard_results_nat["flux"],
        outboard_std_dev_nat["flux"],
        markertype="-",
        color="r",
        label="Neutron Flux Natural Lithium",
    )

    resultsLinat.add_radial_profile_to_plot(
        ax2,
        outboard_mesh,
        outboard_results_nat["(n,Xt)"],
        outboard_std_dev_nat["(n,Xt)"],
        markertype="-",
        color="b",
        label="Tritium Production Natural Lithium",
    )
    resultsLi90.finalize_dual_axis_plot(
        fig2,
        ax1,
        ax2,
        ylabel1="Neutron Flux (n/cm²/s)",
        ylabel2="Tritium Production (reactions/cm$^3$/s)",
        filename="outboard.png",
    )
    ########## in ############
    """
    fig3, ax1, ax2 = resultsLi90.init_phi_plot()
    resultsLi90.add_radial_profile_to_plot(
        ax1,
        inboard_mesh,
        inboard_results["flux"],
        inboard_std_dev["flux"],
        markertype="o",
        color="r",
        label="Neutron Flux",
    )
    resultsLi90.add_radial_profile_to_plot(
        ax2,
        inboard_mesh,
        inboard_results["(n,Xt)"],
        inboard_std_dev["(n,Xt)"],
        markertype="o",
        color="b",
        label="Tritium Production",
    )
    resultsLi90.finalize_dual_axis_plot(
        fig3,
        ax1,
        ax2,
        ylabel1="Neutron Flux (neutrons/source)",
        ylabel2="Tritium Production (reactions/source)",
        filename="inboard.png",
    )
    """

    def get_flux_and_tritium(point):
        flux = []
        flux_std_dev = []
        flux_i, std_dev_i = resultsLinat.get_flux_at_point(
            outboard_results_nat,
            outboard_std_dev_nat,
            outboard_mesh,
            point,
        )
        flux.append(flux_i)
        flux_std_dev.append(std_dev_i)

        flux_i, std_dev_i = resultsLinat.get_flux_at_point(
            outboard_results90,
            outboard_std_dev90,
            outboard_mesh,
            point,
        )
        flux.append(flux_i)
        flux_std_dev.append(std_dev_i)

        flux_i, std_dev_i = resultsLinat.get_flux_at_point(
            outboard_results60,
            outboard_std_dev60,
            outboard_mesh,
            point,
        )
        flux.append(flux_i)
        flux_std_dev.append(std_dev_i)

        flux_i, std_dev_i = resultsLinat.get_flux_at_point(
            outboard_results30,
            outboard_std_dev30,
            outboard_mesh,
            point,
        )
        flux.append(flux_i)
        flux_std_dev.append(std_dev_i)

        tritium = []
        tritium_std_dev = []
        tritium_i, std_dev_i = resultsLinat.get_t_at_point(
            outboard_results_nat,
            outboard_std_dev_nat,
            outboard_mesh,
            point,
        )
        tritium.append(tritium_i)
        tritium_std_dev.append(std_dev_i)

        tritium_i, std_dev_i = resultsLinat.get_t_at_point(
            outboard_results90,
            outboard_std_dev90,
            outboard_mesh,
            point,
        )
        tritium.append(tritium_i)
        tritium_std_dev.append(std_dev_i)

        tritium_i, std_dev_i = resultsLinat.get_t_at_point(
            outboard_results60,
            outboard_std_dev60,
            outboard_mesh,
            point,
        )
        tritium.append(tritium_i)
        tritium_std_dev.append(std_dev_i)

        tritium_i, std_dev_i = resultsLinat.get_t_at_point(
            outboard_results30,
            outboard_std_dev30,
            outboard_mesh,
            point,
        )
        tritium.append(tritium_i)
        tritium_std_dev.append(std_dev_i)
        return flux, tritium, flux_std_dev, tritium_std_dev

    coor_coefs = []
    for i, radius in enumerate(outboard_mesh.r_grid[:-1]):
        flux, tritium, flux_std_dev, tritium_std_dev = get_flux_and_tritium(i)
        coor_coef = np.corrcoef(flux, tritium)[0, 1]
        coor_coefs.append(coor_coef)

    flux, tritium, flux_std_dev, tritium_std_dev = get_flux_and_tritium(0)
    fig3, ax4 = plt.subplots()
    ax4.errorbar(
        flux,
        tritium,
        xerr=flux_std_dev,
        yerr=tritium_std_dev,
        fmt="o",
        ecolor="black",
        capsize=3,
    )
    ax4.set_xlabel("Flux (n/cm$^{2}$/source)")
    ax4.set_ylabel("Tritium Production (reactions/source)")
    fig3.savefig("flux_v_T_outboard")
    plt.show()

    fig4, ax5 = plt.subplots()
    ax5.plot(outboard_mesh.r_grid[:-1], coor_coefs, "o", color="purple")
    ax5.set_xlabel("R (cm))")
    ax5.set_ylabel("Correlation Coefficient")
    fig4.savefig("coor_coef_outboard")
    plt.show()

    ratios = []
    ratio_uncs = []

    ratio, ratio_unc = resultsLinat.calculate_total_ratio(
        full_mesh_results_nat["heating"],
        full_mesh_results_nat["(n,Xt)"],
        full_mesh_std_dev_nat["heating"],
        full_mesh_std_dev_nat["(n,Xt)"],
    )
    ratios.append(ratio * 10e-6)
    ratio_uncs.append(ratio_unc * 10e-6)

    ratio, ratio_unc = resultsLi30.calculate_total_ratio(
        full_mesh_results30["heating"],
        full_mesh_results30["(n,Xt)"],
        full_mesh_std_dev30["heating"],
        full_mesh_std_dev30["(n,Xt)"],
    )
    ratios.append(ratio * 10e-6)
    ratio_uncs.append(ratio_unc * 10e-6)

    ratio, ratio_unc = resultsLi60.calculate_total_ratio(
        full_mesh_results60["heating"],
        full_mesh_results60["(n,Xt)"],
        full_mesh_std_dev60["heating"],
        full_mesh_std_dev60["(n,Xt)"],
    )
    ratios.append(ratio * 10e-6)
    ratio_uncs.append(ratio_unc * 10e-6)

    ratio, ratio_unc = resultsLi90.calculate_total_ratio(
        full_mesh_results90["heating"],
        full_mesh_results90["(n,Xt)"],
        full_mesh_std_dev90["heating"],
        full_mesh_std_dev90["(n,Xt)"],
    )
    ratios.append(ratio * 10e-6)
    ratio_uncs.append(ratio_unc * 10e-6)
    enrichments = [7.5, 30, 60, 90]
    # enrichments = ["LiNat", "Li30", "Li60", "Li90"]
    fig5, ax6 = plt.subplots(figsize=(8, 6))
    ax6.errorbar(
        enrichments,
        ratios,
        yerr=ratio_uncs,
        fmt="o",
        color="orange",
        ecolor="black",
        capsize=7,
    )
    ax6.set_xlabel("Enrichment (%)")
    ax6.set_ylabel("Ratio of Heating to Tritium Production \n (MeV/cm²/reaction)")
    fig5.savefig("ratio.png")
    plt.show()

    """
    resultsLi90.calculate_tbr(
        full_mesh_results["(n,Xt)"], full_mesh_std_dev["(n,Xt)"]
    )
    """
    # heating_data, tritium_data= get_reshaped_heating_and_tritium_data()
    # outboard_flux_data, outboard_tritium_data_flux=get_reshaped_outboard_breeder_flux_data()
    # inboard_flux_data, inboard_tritium_data_flux=get_reshaped_inboard_breeder_flux_data()
    # plot_sum_of_phi_slices(heating_data, tritium_data)
    # get_flux_tally_results(flux_data)
    # calculate_total_ratio(heating_data, tritium_data)
    # calculate_TBR(tritium_data)
    # isolate_outboard_breeder_results(outboard_flux_data, outboard_tritium_data_flux)
    # isolate_inboard_breeder_results(inboard_flux_data, inboard_tritium_data_flux)
    # get_cell_tally_results()


if __name__ == "__main__":
    main()

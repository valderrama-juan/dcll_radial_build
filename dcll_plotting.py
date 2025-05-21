import openmc
import numpy as np
import matplotlib.pyplot as plt


def get_radial_distribution(reshaped_data, score, mesh):
    """
    Calculates radial distribution of tally results for a given score, summed over phi (toroidal) angles

    Arguments:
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

        score (str) : Score of interest

        mesh (openmc.RegularMesh) : The OpenMC mesh object corresponding to the tally given as an argument

    Returns:
        radial_dist (dict) : radial distribution of tally results summed over phi, with standard deviations
    """
    z_grid = mesh.z_grid[:-1]
    z_center = int(len(z_grid) / 2)
    radial_dist_array = np.sum(
        reshaped_data[score]["mean"][:, :, z_center], axis=1
    )
    midplane_std_dev = reshaped_data[score]["std_dev"][:, :, z_center]
    std_dev = np.sqrt(np.sum(midplane_std_dev**2, axis=1))

    radial_dist = {}
    radial_dist["mean"] = radial_dist_array
    radial_dist["std_dev"] = std_dev

    return radial_dist


def plot_heating_vs_tritum(
    heating_results90_dict,
    tritium_results90_dict,
    mesh,
):
    plt.rcParams["axes.labelsize"] = 30  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 26  # Set legend font size

    fig, ax1 = plt.subplots(figsize=(8, 6))
    ax2 = ax1.twinx()

    start = 46
    end = 85

    r_grid = mesh.r_grid[:-1]
    r = r_grid[start:end]
    heating_results90 = heating_results90_dict["mean"][start:end] * 10**-6
    tritium_results90 = tritium_results90_dict["mean"][start:end]
    heating_std_dev90 = heating_results90_dict["std_dev"][start:end] * 10**-6
    tritium_std_dev90 = tritium_results90_dict["std_dev"][start:end]

    ax1.errorbar(
        r,
        heating_results90,
        yerr=heating_std_dev90,
        fmt="none",
        # fmt="s",
        # color="orange",
        ecolor="black",
        capsize=4,
    )
    ax1.step(
        r,
        heating_results90,
        color="orange",
        where="mid",
        label="Heating",
        linestyle="-",
        linewidth=2,
    )

    ax2.errorbar(
        r,
        tritium_results90,
        yerr=tritium_std_dev90,
        fmt="none",
        # fmt="s",
        # color="b",
        ecolor="black",
        capsize=4,
        lw=1,
    )

    ax2.step(
        r,
        tritium_results90,
        color="b",
        where="mid",
        label="Tritium Production",
        linestyle="-",
        linewidth=2,
    )

    ax1.set_xlabel("Radius of Toroidal Model (cm)")
    ax1.set_ylabel("Heating (MeV/cm$^3$/s)")
    ax2.set_ylabel("Tritium Production (reactions/cm$^3$/s)")

    ax1.tick_params(axis="y", labelsize=16)
    ax2.tick_params(axis="y", labelsize=16)
    ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax1.tick_params(axis="x", labelsize=20)

    fig.legend(bbox_to_anchor=(0.65, 1), ncol=2)

    ax1.axvspan(627, 677, facecolor="grey", alpha=0.3)
    ax1.axvspan(923, 973, facecolor="grey", alpha=0.3)
    ax1.axvspan(686, 914, facecolor="grey", alpha=0.15)

    plt.savefig("heating_and_tritium.png")
    plt.subplots_adjust(right=0.7)


def plot_flux_vs_tritum(
    flux_results90_dict,
    tritium_results90_dict,
    flux_resultsNat_dict,
    tritium_resultsNat_dict,
    mesh,
):

    plt.rcParams["axes.labelsize"] = 24  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 16  # Set legend font sizefig

    fig, ax1 = plt.subplots(figsize=(10, 7.5))
    ax2 = ax1.twinx()

    r_grid = mesh.r_grid[:-1]
    r = r_grid - r_grid[0]

    flux_results90 = flux_results90_dict["mean"]
    tritium_results90 = tritium_results90_dict["mean"]
    flux_std_dev90 = flux_results90_dict["std_dev"]
    tritium_std_dev90 = tritium_results90_dict["std_dev"]

    flux_resultsNat = flux_resultsNat_dict["mean"]
    tritium_resultsNat = tritium_resultsNat_dict["mean"]
    flux_std_devNat = flux_resultsNat_dict["std_dev"]
    tritium_std_devNat = tritium_resultsNat_dict["std_dev"]

    ax1.errorbar(
        r,
        flux_results90,
        yerr=flux_std_dev90,
        fmt="--",
        label="Neutron Flux, 90% Enrichment",
        color="r",
        ecolor="black",
        capsize=5,
        lw=2,
    )

    ax1.errorbar(
        r,
        flux_resultsNat,
        yerr=flux_std_devNat,
        fmt="-",
        label="Neutron Flux, Natural Enrichment",
        color="r",
        ecolor="black",
        capsize=5,
        lw=2,
    )

    ax2.errorbar(
        r,
        tritium_results90,
        yerr=tritium_std_dev90,
        fmt="--",
        label="Tritium Production, 90% Enrichment",
        color="b",
        ecolor="black",
        capsize=5,
        lw=2,
    )

    ax2.errorbar(
        r,
        tritium_resultsNat,
        yerr=tritium_std_devNat,
        fmt="-",
        label="Tritium Production, Natural Enrichment",
        color="b",
        ecolor="black",
        capsize=5,
        lw=2,
    )

    ax1.set_xlabel("Depth in Outboard Breeder (cm)")
    ax1.set_ylabel("Neutron Flux (neutrons/cm$^2$/s)")
    ax2.set_ylabel("Tritium Production (reactions/cm$^3$/s)")

    ax1.tick_params(axis="both", labelsize=16)
    ax2.tick_params(axis="y", labelsize=16)
    ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    fig.legend(
        loc="upper right", bbox_to_anchor=(0.9, 0.965)
    )  # bbox_to_anchor=(0.9, 1), ncol=2

    plt.savefig("flux_and_tritium.png")
    plt.tight_layout()
    plt.show()


def plot_energy_spectrum(
    flux_inner_dict_90,
    flux_outer_dict_90,
    flux_inner_dict_nat,
    flux_outer_dict_nat,
    energy_bins,
):
    energy_mids = 0.5 * (energy_bins[:-1] + energy_bins[1:])
    plt.rcParams["axes.labelsize"] = 30  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 26  # Set legend font size
    plt.figure(figsize=(13, 9))
    # plt.stairs(
    #     flux_inner_dict_90["mean"],
    #     energy_bins,
    #     label="Innermost Point 90% Enrichment",
    #     color="red",
    #     linestyle="-",
    #     # fill=True,
    #     # alpha=0.6,
    # )
    # plt.errorbar(
    #     energy_mids,
    #     flux_inner_dict_90["mean"],
    #     flux_inner_dict_90["std_dev"],
    #     fmt="none",
    #     ecolor="black",
    #     capsize=4,
    # )
    plt.stairs(
        flux_outer_dict_90["mean"],
        energy_bins,
        label="90% Enrichment",
        color="red",
        linestyle="-",
        lw=1.5,
        # fill=True,
        # alpha=0.6,
    )
    # plt.errorbar(
    #     energy_mids,
    #     flux_outer_dict_90["mean"],
    #     flux_outer_dict_90["std_dev"],
    #     fmt="none",
    #     ecolor="black",
    #     capsize=4,
    # )
    # plt.stairs(
    #     flux_inner_dict_nat["mean"],
    #     energy_bins,
    #     label="Innermost Point Natural Enrichment",
    #     color="red",
    #     linestyle="-",
    #     # fill=True,
    #     # alpha=0.3,
    # )
    # plt.errorbar(
    #     energy_mids,
    #     flux_inner_dict_nat["mean"],
    #     flux_inner_dict_nat["std_dev"],
    #     fmt="none",
    #     ecolor="black",
    #     capsize=4,
    # )
    plt.stairs(
        flux_outer_dict_nat["mean"],
        energy_bins,
        label="Natural Enrichment",
        color="green",
        linestyle="-",
        lw=1.5,
        # fill=True,
        # alpha=0.3,
    )
    # plt.errorbar(
    #     energy_mids,
    #     flux_outer_dict_nat["mean"],
    #     flux_outer_dict_nat["std_dev"],
    #     fmt="none",
    #     ecolor="black",
    #     capsize=4,
    # )
    # plt.stairs(
    #     flux_inner_dict_90["mean"] / flux_outer_dict_90["mean"],
    #     energy_bins,
    #     label="90% Inner/Outer",
    #     color="blue",
    #     linestyle="-",
    #     # fill=True,
    #     # alpha=0.3,
    # )
    # plt.stairs(
    #     flux_inner_dict_nat["mean"] / flux_outer_dict_nat["mean"],
    #     energy_bins,
    #     label="Natural Inner/Outer",
    #     color="red",
    #     linestyle="-",
    #     # fill=True,
    #     # alpha=0.3,
    # )

    plt.xlabel("Energy (eV)")
    plt.ylabel("Normalized Flux per Unit Lethargy")
    plt.yscale("log")
    plt.xscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.xlim(1, None)
    plt.tight_layout()
    plt.show()
    plt.savefig("h3_spectra.png")


def plot_integral_hist(flux, energy):
    plt.stairs(flux, energy)
    plt.show()


def plot_h3_spectrum(
    h3_inner, h3_outer, h3_inner_nat, h3_outer_nat, energy_bins
):
    plt.rcParams["axes.labelsize"] = 30  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 26  # Set legend font size
    plt.figure(figsize=(8, 6))
    # plt.stairs(
    #     h3_inner,
    #     energy_bins,
    #     label="Innermost Point 90% Enrichment",
    #     color="red",
    #     linestyle="-",
    #     # fill=True,
    #     # alpha=0.6,
    # )
    # plt.stairs(
    #     h3_outer,
    #     energy_bins,
    #     label="Outermost Point 90% Enrichment",
    #     color="blue",
    #     linestyle="-",
    #     # fill=True,
    #     # alpha=0.6,
    # )
    # plt.stairs(
    #     h3_inner_nat,
    #     energy_bins,
    #     label="Innermost Point Natural Enrichment",
    #     color="red",
    #     linestyle="--",
    #     # fill=True,
    #     # alpha=0.3,
    # )
    # plt.stairs(
    #     h3_outer_nat,
    #     energy_bins,
    #     label="Outermost Point Natural Enrichment",
    #     color="blue",
    #     linestyle="--",
    #     # fill=True,
    #     # alpha=0.3,
    # )
    plt.stairs(
        h3_inner_nat / h3_outer_nat,
        energy_bins,
        label="Natural Inner/Outer",
        color="red",
        linestyle="-",
        # fill=True,
        # alpha=0.6,
    )
    plt.stairs(
        h3_inner / h3_outer,
        energy_bins,
        label="90% Inner/Outer",
        color="blue",
        linestyle="-",
        # fill=True,
        # alpha=0.6,
    )
    plt.xlabel("Energy (eV)")
    plt.ylabel("Tritium Production (reactions/cm$^3$/s)")
    plt.yscale("log")
    plt.xscale("log")

    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.xlim(1, None)
    plt.tight_layout()
    plt.show()


def plot_h3_difference(
    h3_inner, h3_outer, h3_inner_nat, h3_outer_nat, energy_bins
):
    plt.rcParams["axes.labelsize"] = 30  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 26  # Set legend font size
    plt.figure(figsize=(8, 6))
    h3_nat = h3_inner_nat - h3_outer_nat
    h3_90 = h3_inner - h3_outer

    plt.stairs(
        h3_90,
        energy_bins,
        label="90% Enrichment",
        color="green",
        linestyle="-",
        # fill=True,
        # alpha=0.6,
    )
    plt.stairs(
        h3_nat,
        energy_bins,
        label="Natural Enrichment",
        color="cyan",
        linestyle="-",
        # fill=True,
        # alpha=0.3,
    )
    plt.xlabel("Energy (eV)")
    plt.ylabel("Tritium Production (reactions/cm$^3$/s)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.xscale("log")
    plt.axvline(14.1e6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_flux_difference(
    flux_inner_dict_90,
    flux_outer_dict_90,
    flux_inner_dict_nat,
    flux_outer_dict_nat,
    energy_bins,
):
    plt.rcParams["axes.labelsize"] = 30  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 26  # Set legend font size
    plt.figure(figsize=(8, 6))
    flux_nat = flux_inner_dict_nat["mean"] - flux_outer_dict_nat["mean"]
    flux_90 = flux_inner_dict_90["mean"] - flux_outer_dict_90["mean"]

    plt.stairs(
        flux_90,
        energy_bins,
        label="90% Enrichment",
        color="red",
        linestyle="-",
        # fill=True,
        # alpha=0.6,
    )
    plt.stairs(
        flux_nat,
        energy_bins,
        label="Natural Enrichment",
        color="blue",
        linestyle="--",
        # fill=True,
        # alpha=0.3,
    )
    plt.xlabel("Energy (eV)")
    plt.ylabel("Flux")
    plt.xscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.axvline(14.1e6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def calculate_heating_to_tritium_ratio(heating_data_dict, tritium_data_dict):
    total_heating = np.sum(heating_data_dict["mean"])
    total_tritium = np.sum(tritium_data_dict["mean"])

    total_heating_unc = np.sqrt(np.sum(heating_data_dict["std_dev"] ** 2))
    total_tritium_unc = np.sqrt(np.sum(tritium_data_dict["std_dev"] ** 2))

    ratio = total_heating / total_tritium

    ratio_uncertainty = ratio * np.sqrt(
        (total_heating_unc / total_heating) ** 2
        + (total_tritium_unc / total_tritium) ** 2
    )

    return ratio, ratio_uncertainty


def plot_heating_and_tritium_ratio(data90, data60, data30, dataNat):
    # argument, data dictionaries
    # call ratio function for each enrichment
    # plot

    ratio90, unc90 = calculate_heating_to_tritium_ratio(
        data90["heating"], data90["(n,Xt)"]
    )
    ratio60, unc60 = calculate_heating_to_tritium_ratio(
        data60["heating"], data60["(n,Xt)"]
    )
    ratio30, unc30 = calculate_heating_to_tritium_ratio(
        data30["heating"], data30["(n,Xt)"]
    )
    ratioNat, uncNat = calculate_heating_to_tritium_ratio(
        dataNat["heating"], dataNat["(n,Xt)"]
    )

    ratios = [ratioNat, ratio30, ratio60, ratio90]
    unc = [uncNat, unc30, unc60, unc90]

    enrichments = [7.5, 30, 60, 90]

    plt.rcParams["axes.labelsize"] = 24  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 18  # Set legend font size
    plt.figure(figsize=(8, 6))
    plt.errorbar(
        enrichments,
        ratios,
        yerr=unc,
        fmt="o",
        color="orange",
        ecolor="black",
        capsize=7,
    )
    plt.set_xlabel("Enrichment (%)")
    plt.set_ylabel(
        "Ratio of Heating to Tritium Production \n (MeV/cm²/reaction)"
    )
    plt.savefig("ratio.png")


def plot_flux_and_tbr_ratio(
    flux_results90_dict,
    tritium_results90_dict,
    flux_resultsNat_dict,
    tritium_resultsNat_dict,
    mesh,
):

    plt.rcParams["axes.labelsize"] = 20  # Set x and y labels font size
    plt.rcParams["legend.fontsize"] = 16  # Set legend font sizefig
    plt.figure(figsize=(8, 6))

    r_grid = mesh.r_grid[:-1]
    r = r_grid - r_grid[0]

    flux_results90 = flux_results90_dict["mean"]
    tritium_results90 = tritium_results90_dict["mean"]
    flux_std_dev90 = flux_results90_dict["std_dev"]
    tritium_std_dev90 = tritium_results90_dict["std_dev"]

    flux_resultsNat = flux_resultsNat_dict["mean"]
    tritium_resultsNat = tritium_resultsNat_dict["mean"]
    flux_std_devNat = flux_resultsNat_dict["std_dev"]
    tritium_std_devNat = tritium_resultsNat_dict["std_dev"]

    ratio90 = tritium_results90 / flux_results90

    std_dev_90 = ratio90 * np.sqrt(
        (tritium_std_dev90 / tritium_results90) ** 2
        + (flux_std_dev90 / flux_results90) ** 2
    )

    ratioNat = tritium_resultsNat / flux_resultsNat

    std_dev_Nat = ratioNat * np.sqrt(
        (tritium_std_devNat / tritium_resultsNat) ** 2
        + (flux_std_devNat / flux_resultsNat) ** 2
    )

    plt.errorbar(
        r,
        ratio90,
        std_dev_90,
        fmt="o",
        color="purple",
        ecolor="black",
        capsize=5,
        markersize=5,
        label="90% Enriched Lithium",
    )

    plt.errorbar(
        r,
        ratioNat,
        std_dev_Nat,
        fmt="o",
        color="green",
        ecolor="black",
        capsize=5,
        markersize=5,
        label="Natural Lithium",
    )

    plt.ylabel("Ratio of Tritium Production to \n Neutron Flux (1/cm)")
    plt.xlabel("Depth in Outboard Breeder (cm)")
    plt.legend()
    plt.tick_params(axis="both", labelsize=14)
    plt.show()

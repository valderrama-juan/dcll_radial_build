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

    def get_reshaped_data(self, tally_name):
        tally = self.sp.get_tally(name=tally_name)
        scores = tally.scores
        mesh = tally.filters[0].mesh
        reshaped_data = {}
        std_dev = {}
        for score in scores:
            slice = tally.get_slice(scores=[score])
            data = slice.get_reshaped_data(expand_dims=True)
            std_dev_data = slice.get_reshaped_data(
                value="std_dev", expand_dims=True
            )
            reshaped_data[score] = data.squeeze(axis=(3, 4))
            std_dev[score] = std_dev_data.squeeze(axis=(3, 4))
        return reshaped_data, std_dev, mesh

    def init_phi_plot(self):
        fig, ax1 = plt.subplots()
        ax2 = ax1.twinx()
        return fig, ax1, ax2

    def add_radial_profile_to_plot(
        self, ax, mesh, reshaped_data, std_dev, markertype, color, label
    ):
        r_grid = mesh.r_grid[:-1]
        z_grid = mesh.z_grid[:-1]
        z_center = int(len(z_grid) / 2)

        radial_sum = np.sum(reshaped_data[:, :, z_center], axis=1)
        midplane_unc = std_dev[:, :, z_center]
        unc = np.sqrt(np.sum(midplane_unc**2, axis=1))

        ax.errorbar(
            r_grid,
            radial_sum,
            yerr=unc,
            fmt=markertype,
            label=label,
            color=color,
            ecolor="black",
            capsize=3,
            markersize=5,
        )
        ax.set_xlabel("R (cm)")
        # ax.grid(True)

    def finalize_dual_axis_plot(
        self, fig, ax1, ax2, ylabel1, ylabel2, filename
    ):
        ax1.set_ylabel(ylabel1, color="r")
        ax2.set_ylabel(ylabel2, color="b")
        ax1.tick_params(axis="y", labelcolor="r")
        ax2.tick_params(axis="y", labelcolor="b")

        ax2.set_yticks(
            np.linspace(
                ax2.get_yticks()[0],
                ax2.get_yticks()[-1],
                len(ax1.get_yticks()) - 2,
            )
        )

        ylim_ax1 = (
            ax1.get_yticks()[-1]
            + (ax1.get_yticks()[1] - ax1.get_yticks()[0]) * 0.75
        )
        ylim_ax2 = (
            ax2.get_yticks()[-1]
            + (ax2.get_yticks()[1] - ax2.get_yticks()[0]) * 0.75
        )

        ax1.set_ylim = [0, ylim_ax1]
        ax2.set_ylim = [0, ylim_ax2]

        fig.legend(loc="upper right", bbox_to_anchor=(1, 0.5))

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

    def calculate_tbr(self, tritium_data, tritium_std_dev):
        tbr = np.sum(tritium_data)
        tbr_unc = np.sqrt(np.sum(tritium_std_dev**2))
        print(f"TBR (mesh) = {tbr} ± {tbr_unc}")

    def plot_heating_vs_tritium(results_list, labels, filename):
        fig, ax1, ax2 = results_list[0].init_phi_plot()

        for results, label in zip(results_list, labels):
            reshaped_data, std_dev, mesh = results.get_reshaped_data(
                "full mesh tally"
            )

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


def main():
    resultsLi90 = DCLLResults("statepointPb157Li90.10.h5")
    resultsLinat = DCLLResults("statepointPb157Linat.10.h5")
    """
    results.make_mesh_to_vtk("full mesh tally", "heating_v_Tmesh.vtk")
    results.make_mesh_to_vtk(
        "outboard mesh tally", "outboard_flux_v_Tmesh.vtk"
    )
    results.make_mesh_to_vtk("inboard mesh tally", "inboard_flux_v_Tmesh.vtk")
    """
    full_mesh_results, full_mesh_std_dev, full_mesh = (
        resultsLi90.get_reshaped_data("full mesh tally")
    )
    full_mesh_results_nat, full_mesh_std_dev_nat, full_mesh_nat = (
        resultsLinat.get_reshaped_data("full mesh tally")
    )
    outboard_results, outboard_std_dev, outboard_mesh = (
        resultsLi90.get_reshaped_data("outboard mesh tally")
    )
    outboard_results_nat, outboard_std_dev_nat, outboard_mesh_nat = (
        resultsLinat.get_reshaped_data("outboard mesh tally")
    )
    inboard_results, inboard_std_dev, inboard_mesh = (
        resultsLi90.get_reshaped_data("inboard mesh tally")
    )
    ####### FULL MESH ########
    fig, ax1, ax2 = resultsLi90.init_phi_plot()
    resultsLi90.add_radial_profile_to_plot(
        ax1,
        full_mesh,
        full_mesh_results["heating"],
        full_mesh_std_dev["heating"],
        markertype="o",
        color="r",
        label="Heating",
    )
    resultsLi90.add_radial_profile_to_plot(
        ax2,
        full_mesh,
        full_mesh_results["(n,Xt)"],
        full_mesh_std_dev["(n,Xt)"],
        markertype="o",
        color="b",
        label="Tritium Production",
    )
    resultsLi90.finalize_dual_axis_plot(
        fig,
        ax1,
        ax2,
        ylabel1="Heating (eV/cm²/source)",
        ylabel2="Tritium Production (reactions/source)",
        filename="heating_vs_tbr.png",
    )

    resultsLi90.get_cell_tally_tbr("breeder H3-production")

    ######## Out #######

    fig2, ax1, ax2 = resultsLi90.init_phi_plot()
    resultsLi90.add_radial_profile_to_plot(
        ax1,
        outboard_mesh,
        outboard_results["flux"],
        outboard_std_dev["flux"],
        markertype="--",
        color="r",
        label="Neutron Flux Li90",
    )
    resultsLi90.add_radial_profile_to_plot(
        ax2,
        outboard_mesh,
        outboard_results["(n,Xt)"],
        outboard_std_dev["(n,Xt)"],
        markertype="--",
        color="b",
        label="Tritium Production Li90",
    )
    resultsLinat.add_radial_profile_to_plot(
        ax1,
        outboard_mesh_nat,
        outboard_results_nat["flux"],
        outboard_std_dev_nat["flux"],
        markertype="-",
        color="r",
        label="Neutron Flux LiNat",
    )

    resultsLinat.add_radial_profile_to_plot(
        ax2,
        outboard_mesh_nat,
        outboard_results_nat["(n,Xt)"],
        outboard_std_dev_nat["(n,Xt)"],
        markertype="-",
        color="b",
        label="Tritium Production LiNat",
    )
    resultsLi90.finalize_dual_axis_plot(
        fig2,
        ax1,
        ax2,
        ylabel1="Neutron Flux (neutrons/source)",
        ylabel2="Tritium Production (reactions/source)",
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
    r_grid = outboard_mesh.r_grid[:-1]
    z_grid = outboard_mesh.z_grid[:-1]
    z_center = int(len(z_grid) / 2)

    radial_sum = np.sum(outboard_results["flux"][:, :, z_center], axis=1)
    midplane_unc = outboard_std_dev["flux"][:, :, z_center]
    unc = np.sqrt(np.sum(midplane_unc**2, axis=1))

    resultsLi90.calculate_total_ratio(
        full_mesh_results["heating"],
        full_mesh_results["(n,Xt)"],
        full_mesh_std_dev["heating"],
        full_mesh_std_dev["(n,Xt)"],
    )
    resultsLi90.calculate_tbr(full_mesh_results["(n,Xt)"], full_mesh_std_dev["(n,Xt)"])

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
    """


if __name__ == "__main__":
    main()

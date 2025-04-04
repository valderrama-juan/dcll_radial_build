import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats


class DCLLResults:
    def __init__(self, statepoint_file="statepoint.10.h5"):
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
        reshaped_data = {}
        for score in scores:
            slice = tally.get_slice(scores=[score])
            data = slice.get_reshaped_data(expand_dims=True)
            reshaped_data[score] = data.squeeze(axis=(3, 4))
        return reshaped_data

    def plot_sum_of_phi_slices(self, results, mesh_id, filename, markertype):
        mesh = self.sp.meshes[mesh_id]
        tally = self.sp.get_tally(id=mesh_id)
        scores = tally.scores
        r_grid = mesh.r_grid[:-1]
        z_grid = mesh.z_grid[:-1]
        z_center = int(len(z_grid) / 2)

        data_totals = {}

        for score in scores:
            dataset = results[score]
            total = np.sum(dataset[:, :, z_center], axis=1)
            data_totals[score] = total

        labels = []
        ylabels = []

        for i, score in enumerate(scores):

            if score == "heating":
                labels.append("Heating")
                ylabels.append("Heating (eV/cm$^{2}$/source)")
            elif score == "flux":
                labels.append("Flux")
                ylabels.append("Flux (n/cm$^{2}$/source)")
            elif score == "(n,Xt)":
                labels.append("Tritium Production")
                ylabels.append("Tritium Production (Reactions/source)")

        fig, ax1 = plt.subplots()

        ax1.plot(
            r_grid,
            data_totals[scores[0]],
            markertype,
            color="r",
            label=labels[0],
            markersize=1,
        )
        ax1.set_xlabel("R (cm)")

        ax1.set_ylabel(ylabels[0])
        ax1.tick_params(axis="y", labelcolor="r")

        ax2 = ax1.twinx()

        ax2.plot(
            r_grid,
            data_totals[scores[1]],
            markertype,
            color="b",
            label=labels[1],
            markersize=1,
        )
        ax2.set_ylabel(ylabels[1])
        ax2.tick_params(axis="y", labelcolor="b")

        fig.legend()

        plt.savefig(filename, bbox_inches="tight")

    def get_cell_tally_tbr(self, tally_name):
        cell_tally = self.sp.get_tally(name="breeder H3-production")
        tbr = cell_tally.mean[0][0][0]
        print(f"TBR (cell)= {tbr}")

    def calculate_total_ratio(self, heating_data, tritium_data):
        total_heating = np.sum(heating_data)
        total_tritium = np.sum(tritium_data)
        ratio = total_heating / total_tritium
        print(f"ratio = {ratio}")

    def calculate_tbr(self, tritium_data):
        tbr = np.sum(tritium_data)
        print(f"TBR (mesh) = {tbr}")


def main():
    results = DCLLResults()

    results.make_mesh_to_vtk("full mesh tally", "heating_v_Tmesh.vtk")
    results.make_mesh_to_vtk(
        "outboard mesh tally", "outboard_flux_v_Tmesh.vtk"
    )
    results.make_mesh_to_vtk("inboard mesh tally", "inboard_flux_v_Tmesh.vtk")

    full_mesh_results = results.get_reshaped_data("full mesh tally")
    outboard_results = results.get_reshaped_data("outboard mesh tally")
    inboard_results = results.get_reshaped_data("inboard mesh tally")
    """
    results.plot_sum_of_phi_slices(
        full_mesh_results, 1, "heating_v_T.png", "-"
    )
    results.plot_sum_of_phi_slices(
        outboard_results, 3, "outboard_results.png", "o"
    )
    results.plot_sum_of_phi_slices(
        inboard_results, 4, "inboard_results.png", "o"
    )
    """
    results.get_cell_tally_tbr(5)
    results.calculate_total_ratio(
        full_mesh_results["heating"], full_mesh_results["(n,Xt)"]
    )
    results.calculate_tbr(full_mesh_results["(n,Xt)"])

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

import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats


def get_reshaped_tally_data():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    tally = sp.get_tally()
    print(tally.mean.shape)
    tally_data = tally.mean.reshape(*mesh.dimension)
    return tally_data

def get_reshaped_heating_and_tritium_data():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    tally = sp.get_tally()
    heating = tally.get_slice(scores=["heating"])
    tritium = tally.get_slice(scores=["(n,Xt)"])
    heating_data = heating.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='mesh.vtk', datasets={'heating':heating_data, 'tritium':tritium_data}, volume_normalization=False)
    return heating_data , tritium_data

def plot_sum_of_phi_slices(heating_data, tritium_data):
    # sum of phi slices at the center
    print(heating_data.shape[2])
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    r_grid = np.linspace(0, 1200, 99)
    #r_grid=mesh.r_grid
    #r_max = mesh.r_grid[-1]
    total_heating = np.sum(heating_data[49, :, :], axis=0)
    total_tritium = np.sum(tritium_data[49, :, :], axis=0)
    fig, ax1 = plt.subplots()

    ax1.plot(r_grid, total_heating, color="r", label="Heating")
    ax1.set_xlabel("R (cm)")
    ax1.set_ylabel("Heating (eV/cm$^{2}$/source)")
    ax1.tick_params(axis="y", labelcolor="r")

    ax2 = ax1.twinx()

    ax2.plot(r_grid, total_tritium, color="b", label="Tritium")
    ax2.set_ylabel("Tritium Production (reactions/source)")
    ax2.tick_params(axis="y", labelcolor="b")

    fig.legend()

    plt.savefig("HvT.png")
    plt.show()

def calculate_total_ratio(heating_data, tritium_data):
    total_heating = np.sum(heating_data)
    total_tritium = np.sum(tritium_data)
    ratio = total_heating / total_tritium
    print(f"ratio = {ratio}")


def main():
    #tally_data=get_reshaped_tally_data()
    heating_data, tritium_data=get_reshaped_heating_and_tritium_data()
    plot_sum_of_phi_slices(heating_data, tritium_data)
    calculate_total_ratio(heating_data, tritium_data)


if __name__ == "__main__":
    main()

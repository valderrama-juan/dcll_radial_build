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
    mesh_tally = sp.get_tally(id=1)
    heating = mesh_tally.get_slice(scores=["heating"])
    tritium = mesh_tally.get_slice(scores=["(n,Xt)"])
    heating_data = heating.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='mesh.vtk', datasets={'heating':heating_data, 'tritium':tritium_data}, volume_normalization=True)
    return heating_data , tritium_data

def get_cell_tally_results():
    sp = openmc.StatePoint('statepoint.10.h5')
    cell_tally = sp.get_tally(id=3)
    tbr=cell_tally.mean[0][0][0]
    print(f"TBR (cell)= {tbr}")


def plot_sum_of_phi_slices(heating_data, tritium_data):
    # sum of phi slices at the center
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    r_grid = np.linspace(0, 1200, 98)
    total_heating = np.sum(heating_data[49, :, :], axis=0)
    total_tritium = np.sum(tritium_data[49, :, :], axis=0)
    fig, ax1 = plt.subplots()

    ax1.plot(r_grid, total_heating, 'o', color="r", label="Heating", markersize=1)
    ax1.set_xlabel("R (cm)")
    ax1.set_ylabel("Heating (eV/cm$^{2}$/source)")
    ax1.tick_params(axis="y", labelcolor="r")

    ax2 = ax1.twinx()

    ax2.plot(r_grid, total_tritium, 'o', color="b", label="Tritium", markersize=1)
    ax2.set_ylabel("Tritium Production (reactions/source)")
    ax2.tick_params(axis="y", labelcolor="b")

    fig.legend()

    plt.savefig("HvT.png")
    #plt.show()

def get_flux_tally_results():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[2]
    
    r_grid = np.linspace(0, 1200, 98)
    flux_tally = sp.get_tally(id=2)
    flux_data = flux_tally.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='flux_mesh.vtk', datasets={'flux':flux_data}, volume_normalization=True)
    print (flux_data.shape)
    total_flux=np.sum(flux_data[0,:,:], axis=0)
    flux=flux_data[:,20,:]


    fig, ax3 = plt.subplots()

    ax3.plot(r_grid, flux, color="r", label="Flux")
    ax3.set_xlabel("R (cm)")
    ax3.set_ylabel("Flux (eV/cm$^{2}$/source)")
    ax3.tick_params(axis="y", labelcolor="r")
    plt.savefig("Flux.png")
    plt.show

def calculate_total_ratio(heating_data, tritium_data):
    total_heating = np.sum(heating_data)
    total_tritium = np.sum(tritium_data)
    ratio = total_heating / total_tritium
    print(f"ratio = {ratio}")

def calculate_TBR(tritium_data):
    tbr=np.sum(tritium_data)
    print(f"TBR (mesh)= {tbr}")

def main():
    #tally_data=get_reshaped_tally_data()
    heating_data, tritium_data=get_reshaped_heating_and_tritium_data()
    plot_sum_of_phi_slices(heating_data, tritium_data)
    get_flux_tally_results()
    calculate_total_ratio(heating_data, tritium_data)
    calculate_TBR(tritium_data)
    #get_cell_tally_results()


if __name__ == "__main__":
    main()

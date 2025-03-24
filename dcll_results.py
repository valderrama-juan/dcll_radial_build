import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats

def make_heating_and_tritium_mesh_to_vtk():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    mesh_tally = sp.get_tally(id=1)
    heating = mesh_tally.get_slice(scores=["heating"])
    tritium = mesh_tally.get_slice(scores=["(n,Xt)"])
    heating_data = heating.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='HTmesh.vtk', datasets={'heating':heating_data, 'tritium':tritium_data}, volume_normalization=True)
 
def make_flux_mesh_to_vtk():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[2]
    flux_tally = sp.get_tally(id=2)
    flux = flux_tally.get_slice(scores=["flux"])
    tritium = flux_tally.get_slice(scores=["(n,Xt)"])
    flux_data = flux.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='flux_mesh.vtk', datasets={'flux':flux_data, 'tritium':tritium_data}, volume_normalization=True)
    
def make_outboard_mesh_to_vtk():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[3]
    flux_tally = sp.get_tally(id=3)
    flux = flux_tally.get_slice(scores=["flux"])
    tritium = flux_tally.get_slice(scores=["(n,Xt)"])
    flux_data = flux.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='outboard_mesh.vtk', datasets={'flux':flux_data, 'tritium':tritium_data}, volume_normalization=True)
    
def make_inboard_mesh_to_vtk():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[4]
    flux_tally = sp.get_tally(id=4)
    flux = flux_tally.get_slice(scores=["flux"])
    tritium = flux_tally.get_slice(scores=["(n,Xt)"])
    flux_data = flux.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    mesh.write_data_to_vtk(filename='inboard_mesh.vtk', datasets={'flux':flux_data, 'tritium':tritium_data}, volume_normalization=True)
    
def get_reshaped_heating_and_tritium_data():
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    mesh_tally = sp.get_tally(id=1)
    heating_slice = mesh_tally.get_slice(scores=["heating"])
    tritium_slice = mesh_tally.get_slice(scores=["(n,Xt)"])

    heating=heating_slice.get_reshaped_data(expand_dims=True)
    heating_data=heating.squeeze()
    tritium=tritium_slice.get_reshaped_data(expand_dims=True)
    tritium_data=tritium.squeeze()

    return heating_data, tritium_data

def get_reshaped_flux_data():
    sp = openmc.StatePoint('statepoint.10.h5')
    flux_tally = sp.get_tally(id=3)

    flux_slice = flux_tally.get_slice(scores=["flux"])
    tritium_slice= flux_tally.get_slice(scores=["(n,Xt)"])

    flux = flux_slice.get_reshaped_data(expand_dims=True)
    tritium = tritium_slice.get_reshaped_data(expand_dims=True)
    flux_data= flux.squeeze(axis=(3, 4))
    tritium_data_flux= tritium.squeeze(axis=(3, 4))
    return flux_data, tritium_data_flux

def get_reshaped_outboard_breeder_flux_data():
    sp = openmc.StatePoint('statepoint.10.h5')
    breeder_tally = sp.get_tally(id=3)

    flux_slice = breeder_tally.get_slice(scores=["flux"])
    tritium_slice= breeder_tally.get_slice(scores=["(n,Xt)"])

    flux = flux_slice.get_reshaped_data(expand_dims=True)
    tritium = tritium_slice.get_reshaped_data(expand_dims=True)
    flux_data= flux.squeeze(axis=(3, 4))
    tritium_data_flux= tritium.squeeze(axis=(3, 4))
    return flux_data, tritium_data_flux

def get_reshaped_inboard_breeder_flux_data():
    sp = openmc.StatePoint('statepoint.10.h5')
    breeder_tally = sp.get_tally(id=4)

    flux_slice = breeder_tally.get_slice(scores=["flux"])
    tritium_slice= breeder_tally.get_slice(scores=["(n,Xt)"])

    flux = flux_slice.get_reshaped_data(expand_dims=True)
    tritium = tritium_slice.get_reshaped_data(expand_dims=True)
    flux_data= flux.squeeze(axis=(3, 4))
    tritium_data_flux= tritium.squeeze(axis=(3, 4))
    return flux_data, tritium_data_flux

def plot_sum_of_phi_slices(heating_data, tritium_data):
    # sum of phi slices at the center
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[1]
    r_grid = mesh.r_grid[:-1]

    total_heating = np.sum(heating_data[:, :, 49], axis=1)
    total_tritium = np.sum(tritium_data[:, :, 49], axis=1)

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

def get_flux_tally_results(flux_data):
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[3]
    r_grid = mesh.r_grid[:-1]

    total_flux=np.sum(flux_data[:,:,0], axis=1)

    fig, ax3 = plt.subplots()

    ax3.plot(r_grid, total_flux, color="r", label="Flux")
    ax3.set_xlabel("R (cm)")
    ax3.set_ylabel("Flux (n/cm$^{2}$/source)")
    ax3.tick_params(axis="y", labelcolor="r")
    plt.savefig("Flux.png")
    plt.show

def calculate_TBR(tritium_data):
    tbr=np.sum(tritium_data)
    print(f"TBR (mesh)= {tbr}")

def get_cell_tally_results():
    sp = openmc.StatePoint('statepoint.10.h5')
    cell_tally = sp.get_tally(id=3)
    tbr=cell_tally.mean[0][0][0]
    print(f"TBR (cell)= {tbr}")

def calculate_total_ratio(heating_data, tritium_data):
    total_heating = np.sum(heating_data)
    total_tritium = np.sum(tritium_data)
    ratio = total_heating / total_tritium
    print(f"ratio = {ratio}")

def isolate_outboard_breeder_results(outboard_flux_data, outboard_tritium_data_flux):
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[3]
    r_grid = mesh.r_grid[:-1]

    outboard_total_flux=np.sum(outboard_flux_data[:,:,0], axis=1)
    outboard_total_tritium = np.sum(outboard_tritium_data_flux[:, :, 0], axis=1)

    fig, ax4 = plt.subplots()
    ax4.set_xlabel("R (cm)")
    ax4.set_title("Outboard Breeder Tritium and Flux")

    ax4.plot(r_grid, outboard_total_tritium, 'o', color="r", label="Tritium")
    ax4.set_ylabel("Tritium (reactions/source)")
    ax4.tick_params(axis="y", labelcolor="r")

    ax5 = ax4.twinx()

    ax5.plot(r_grid, outboard_total_flux, 'o', color="b", label="Flux")
    ax5.set_ylabel("Flux (n/cm$^{2}$/source)")
    ax5.tick_params(axis="y", labelcolor="b")
    
    plt.savefig("Outboard Breeder Tritium and Flux.png")
    plt.show()

def isolate_inboard_breeder_results(inboard_flux_data, inboard_tritium_data_flux):
    sp = openmc.StatePoint('statepoint.10.h5')
    mesh = sp.meshes[4]
    r_grid = mesh.r_grid[:-1]

    inboard_total_flux=np.sum(inboard_flux_data[:,:,0], axis=1)
    inboard_total_tritium = np.sum(inboard_tritium_data_flux[:, :, 0], axis=1)

    fig, ax6 = plt.subplots()
    ax6.set_xlabel("R (cm)")
    ax6.set_title("Inboard Breeder Tritium and Flux")

    ax6.plot(r_grid, inboard_total_tritium, 'o', color="r", label="Tritium")
    ax6.set_ylabel("Tritium (reactions/source)")
    ax6.tick_params(axis="y", labelcolor="r")

    ax7 = ax6.twinx()

    ax7.plot(r_grid, inboard_total_flux, 'o', color="b", label="Flux")
    ax7.set_ylabel("Flux (n/cm$^{2}$/source)")
    ax7.tick_params(axis="y", labelcolor="b")
    
    plt.savefig("Inboard Breeder Tritium and Flux.png")
    plt.show()

def main():
    #make_heating_and_tritium_mesh_to_vtk()
    #make_flux_mesh_to_vtk()
    make_outboard_mesh_to_vtk()
    make_inboard_mesh_to_vtk()
    #heating_data, tritium_data= get_reshaped_heating_and_tritium_data()
    outboard_flux_data, outboard_tritium_data_flux=get_reshaped_outboard_breeder_flux_data()
    inboard_flux_data, inboard_tritium_data_flux=get_reshaped_inboard_breeder_flux_data()
    #plot_sum_of_phi_slices(heating_data, tritium_data)
    #get_flux_tally_results(flux_data)
    #calculate_total_ratio(heating_data, tritium_data)
    #calculate_TBR(tritium_data)
    #isolate_outboard_breeder_results(outboard_flux_data, outboard_tritium_data_flux)
    #isolate_inboard_breeder_results(inboard_flux_data, inboard_tritium_data_flux)
    #get_cell_tally_results()


if __name__ == "__main__":
    main()

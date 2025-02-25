import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats
import math

def get_results():
    sp=openmc.StatePoint('statepoint.10.h5')
    tally=sp.get_tally()
    tally_data = tally.get_reshaped_data(expand_dims=True)
    mesh=sp.meshes[1]
    r_grid = np.linspace(0, 1200, 199)
    #z_grid = np.linspace(-300, 300, 100)
    #phi_grid = np.linspace(0, 2 * np.pi)
    heating = tally.get_slice(scores=['heating'])
    tritium = tally.get_slice(scores=['(n,Xt)'])
    heating_data = heating.mean.reshape(*mesh.dimension)
    tritium_data = tritium.mean.reshape(*mesh.dimension)
    #ratio=heating_data/tritium_data
    

    #print(len(mesh))
    print(heating_data.shape)
    print(tritium_data.shape)
    #print(heating_data[49][0])
    #print(heating_data[:,25,49])
    print(mesh.volumes.shape)
    mesh.write_data_to_vtk(filename='mesh.vtk', datasets={'heating':heating_data, 'tritium':tritium_data}, volume_normalization=False)
    #write to vtk
    #plt.plot(r_grid,heating_data[49,0,:])
    #plt.savefig('plot.png')
    
    # sum of phi slices at the center
    total_heating=np.sum(heating_data[99,:,:], axis=0)
    total_tritium=np.sum(tritium_data[99,:,:], axis=0)
    fig, ax1 = plt.subplots()

    ax1.plot(r_grid,total_heating, color='r', label='Heating')
    ax1.set_xlabel('R (cm)')
    ax1.set_ylabel('Heating (eV/cm$^{2}$/source)')
    ax1.tick_params(axis='y', labelcolor='r')

    ax2 = ax1.twinx()

    ax2.plot(r_grid, total_tritium, color='b', label='Tritium')
    ax2.set_ylabel('Tritium Production (reactions/source)')
    ax2.tick_params(axis='y', labelcolor='b')

    fig.legend()

    plt.savefig('HvT.png')
    plt.show()

    







    #print(heating.mean)
    
    #print(mesh)
    #print(mesh.keys)


get_results()
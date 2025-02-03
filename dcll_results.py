import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats
import math

def get_results():
    sp=openmc.StatePoint('statepoint.10.h5')
    tally=sp.get_tally()
    tally_data = tally.get_reshaped_data(expand_dims=True)

    heating = tally.get_slice(scores=['heating'])
    tritium = tally.get_slice(scores=['(n,Xt)'])
    heating_data = heating.get_reshaped_data(expand_dims=True)
    tritium_data = tritium.get_reshaped_data(expand_dims=True)

    mesh=sp.meshes
    print(tally.shape)
    print(mesh[1])
    print(len(mesh))
    




    #print(heating.mean)
    
    #print(mesh)
    #print(mesh.keys)


get_results()
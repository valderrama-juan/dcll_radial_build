import openmc
import numpy as np
import matplotlib.pyplot as plt
import openmc.stats
import math

def get_results():
    sp=openmc.StatePoint('statepoint.10.h5')
    tally=sp.get_tally()

    heating = tally.get_slice(scores=['heating'])
    tritium = tally.get_slice(scores=['(n,Xt)'])
    print(tally.mean.shape)
    print(tally.mean, tally.std_dev)
    print(heating.mean.shape)
    print(heating.mean, heating.std_dev)
    print(tritium.mean.shape)
    print(tritium.mean, tritium.std_dev)
    print(heating.sum)
    print(tritium.sum)

    #mesh=sp.meshes
    #heating.mean.reshape(mesh.dimension)
    #heating.std_dev.shape = ()
    #heating.mean.shape = ()
    #tritium.std_dev.shape = ()
    #tritium.mean.shape = ()
    #fig=plt.plot()
    #fig.imshow(heating.mean)
    #fig2=plt.plot()
    #fig2.imshow(tritium.mean)

get_results()
import openmc

model=openmc.model.Model.from_model_xml("model.xml")

plot = openmc.Plot()
plot.basis = 'xz'
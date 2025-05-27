import json
import openmc
import dcll_postprocessing
import numpy as np

with openmc.StatePoint("statepointfwEnergy.10.h5") as sp:
    source_strength = dcll_postprocessing.estimate_source_stength_from_fw(sp)

results = {}
with openmc.StatePoint("statepointPb157Li90.10.h5") as sp:
    dcll_postprocessing.make_mesh_to_vtk(
        sp, "full mesh tally", "mesh_to_vtk_test.vtk"
    )
    results["fullmesh_heating_90"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "full mesh tally", "heating", source_strength
        )
    )
    results["fullmesh_tritium_90"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "full mesh tally", "(n,Xt)", source_strength
        )
    )
    results["global_heating_90"], results["global_tritium_90"] = (
        dcll_postprocessing.get_global_heating_and_tritium(sp, source_strength)
    )


with openmc.StatePoint("statepointPb157Li60.10.h5") as sp:
    results["global_heating_60"], results["global_tritium_60"] = (
        dcll_postprocessing.get_global_heating_and_tritium(sp, source_strength)
    )


with openmc.StatePoint("statepointPb157Li30.10.h5") as sp:
    results["global_heating_30"], results["global_tritium_30"] = (
        dcll_postprocessing.get_global_heating_and_tritium(sp, source_strength)
    )


with openmc.StatePoint("statepointPb157Linat.10.h5") as sp:
    results["fullmesh_heating_Nat"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "full mesh tally", "heating", source_strength
        )
    )
    results["fullmesh_tritium_Nat"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "full mesh tally", "(n,Xt)", source_strength
        )
    )
    results["global_heating_Nat"], results["global_tritium_Nat"] = (
        dcll_postprocessing.get_global_heating_and_tritium(sp, source_strength)
    )


with openmc.StatePoint("statepointPb157Li90.1000.h5") as sp:
    (
        results["flux_energy_sprectrum_inner_90"],
        results["flux_energy_sprectrum_outer_90"],
    ) = dcll_postprocessing.get_energy_spectrum_with_lethargy(
        sp, "outboard mesh tally"
    )

    results["outboard_flux_90"] = dcll_postprocessing.get_radial_distribution(
        sp, "outboard mesh tally", "flux", source_strength
    )
    results["outboard_tritium_90"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "outboard mesh tally", "(n,Xt)", source_strength
        )
    )
    results["tbr_cell_tally_result"] = (
        dcll_postprocessing.get_cell_tally_result(sp, "breeder H3-production")
    )


with openmc.StatePoint("statepointPb157LiNat.1000.h5") as sp:
    (
        results["flux_energy_sprectrum_inner_Nat"],
        results["flux_energy_sprectrum_outer_Nat"],
    ) = dcll_postprocessing.get_energy_spectrum_with_lethargy(
        sp, "outboard mesh tally"
    )
    results["outboard_flux_Nat"] = dcll_postprocessing.get_radial_distribution(
        sp, "outboard mesh tally", "flux", source_strength
    )
    results["outboard_tritium_Nat"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "outboard mesh tally", "(n,Xt)", source_strength
        )
    )


with openmc.StatePoint("statepointPb157Li90H3.10.h5") as sp:
    results["h3_inner_90"], results["h3_outer_90"] = (
        dcll_postprocessing.get_h3_spectrum(sp, "outboard mesh tally")
    )

with openmc.StatePoint("statepointPb157LinatH3.10.h5") as sp:
    results["h3_inner_Nat"], results["h3_outer_Nat"] = (
        dcll_postprocessing.get_h3_spectrum(sp, "outboard mesh tally")
    )


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


with open("data.json", "w") as data:
    json.dump(results, data, cls=NumpyEncoder, indent=2)

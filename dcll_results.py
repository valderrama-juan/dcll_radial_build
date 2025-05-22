import openmc
import json
import dcll_postprocessing
import dcll_plotting
import numpy as np


with openmc.StatePoint("statepointfwEnergy.10.h5") as sp:
    source_strength = dcll_postprocessing.estimate_source_stength_from_fw(sp)

results = {}
with openmc.StatePoint("statepointPb157Li90.10.h5") as sp:
    tally = sp.get_tally(name="full mesh tally")
    full_mesh = tally.find_filter(openmc.MeshFilter).mesh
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
    tally = sp.get_tally(name="outboard mesh tally")
    outboard_mesh = tally.find_filter(openmc.MeshFilter).mesh
    flux_inner_dict_90, flux_outer_dict_90, energy_bins = (
        dcll_postprocessing.get_energy_spectrum_with_lethargy(
            sp, "outboard mesh tally"
        )
    )
    results["outboard_flux_90"] = dcll_postprocessing.get_radial_distribution(
        sp, "outboard mesh tally", "flux", source_strength
    )
    results["outboard_tritium_90"] = (
        dcll_postprocessing.get_radial_distribution(
            sp, "outboard mesh tally", "(n,Xt)", source_strength
        )
    )


with openmc.StatePoint("statepointPb157LiNat.1000.h5") as sp:
    flux_inner_dict_nat, flux_outer_dict_nat, _ = (
        dcll_postprocessing.get_energy_spectrum_with_lethargy(
            sp, "outboard mesh tally"
        )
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
    h3_inner, h3_outer, _ = dcll_postprocessing.get_h3_spectrum(
        sp, "outboard mesh tally", source_strength
    )

with openmc.StatePoint("statepointPb157LinatH3.10.h5") as sp:
    h3_inner_nat, h3_outer_nat, _ = dcll_postprocessing.get_h3_spectrum(
        sp, "outboard mesh tally", source_strength
    )


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


with open("data.json", "w") as data:
    json.dump(results, data, cls=NumpyEncoder, indent=2)


dcll_plotting.plot_heating_vs_tritum(full_mesh)

# dcll_plotting.plot_flux_vs_tritum(
#     flux_results90,
#     tritium_results90,
#     flux_resultsNat,
#     tritium_resultsNat,
#     outboard_mesh,
# )

# dcll_plotting.plot_flux_and_tbr_ratio(
#     flux_results90,
#     tritium_results90,
#     flux_resultsNat,
#     tritium_resultsNat,
#     outboard_mesh,
# )

# dcll_plotting.plot_energy_spectrum(
#     flux_inner_dict_90,
#     flux_outer_dict_90,
#     flux_inner_dict_nat,
#     flux_outer_dict_nat,
#     energy_bins,
# )


# dcll_plotting.plot_h3_spectrum(
#     h3_inner, h3_outer, h3_inner_nat, h3_outer_nat, energy_bins
# )


# dcll_plotting.plot_heating_and_tritium_ratio(
#     reshaped_data90, reshaped_data60, reshaped_data30, reshaped_dataNat
# )

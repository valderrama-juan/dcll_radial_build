import openmc
import dcll_postprocessing
import dcll_plotting


with openmc.StatePoint("statepointfwEnergy.10.h5") as sp:
    source_strength = dcll_postprocessing.estimate_source_stength_from_fw(sp)

with openmc.StatePoint("statepointPb157Li90.10.h5") as sp:
    reshaped_data90, full_mesh = dcll_postprocessing.get_reshaped_data(
        sp, "full mesh tally", source_strength
    )
    reshaped_data_out_90, outboard_mesh = (
        dcll_postprocessing.get_reshaped_data(
            sp, "outboard mesh tally", source_strength
        )
    )

# with openmc.StatePoint("statepointPb157Li60.10.h5") as sp:
#     reshaped_data60, _ = dcll_postprocessing.get_reshaped_data(
#         sp, "full mesh tally", source_strength
#     )

# with openmc.StatePoint("statepointPb157Li30.10.h5") as sp:
#     reshaped_data30, _ = dcll_postprocessing.get_reshaped_data(
#         sp, "full mesh tally", source_strength
#     )

with openmc.StatePoint("statepointPb157Linat.10.h5") as sp:
    reshaped_dataNat, _ = dcll_postprocessing.get_reshaped_data(
        sp, "full mesh tally", source_strength
    )

    # reshaped_data_out_Nat, _ = dcll_postprocessing.get_reshaped_data(
    #     sp, "outboard mesh tally", source_strength
    # )

with openmc.StatePoint("statepointPb157Li90.1000.h5") as sp:
    flux_inner_dict_90, flux_outer_dict_90, energy_bins = (
        dcll_postprocessing.get_energy_spectrum_with_lethargy(
            sp, "outboard mesh tally"
        )
    )
    reshaped_data_out_90, _ = dcll_postprocessing.get_reshaped_data(
        sp, "outboard mesh tally", source_strength
    )


with openmc.StatePoint("statepointPb157LiNat.1000.h5") as sp:
    flux_inner_dict_nat, flux_outer_dict_nat, _ = (
        dcll_postprocessing.get_energy_spectrum_with_lethargy(
            sp, "outboard mesh tally"
        )
    )
    reshaped_data_out_Nat, _ = dcll_postprocessing.get_reshaped_data(
        sp, "outboard mesh tally", source_strength
    )

with openmc.StatePoint("statepointPb157Li90H3.10.h5") as sp:
    h3_inner, h3_outer, _ = dcll_postprocessing.get_h3_spectrum(
        sp, "outboard mesh tally", source_strength
    )

with openmc.StatePoint("statepointPb157LinatH3.10.h5") as sp:
    h3_inner_nat, h3_outer_nat, _ = dcll_postprocessing.get_h3_spectrum(
        sp, "outboard mesh tally", source_strength
    )

heating_results90 = dcll_plotting.get_radial_distribution(
    reshaped_data90, "heating", full_mesh
)
tritium_results90 = dcll_plotting.get_radial_distribution(
    reshaped_data90, "(n,Xt)", full_mesh
)
heating_resultsNat = dcll_plotting.get_radial_distribution(
    reshaped_dataNat, "heating", full_mesh
)
tritium_resultsNat = dcll_plotting.get_radial_distribution(
    reshaped_dataNat, "(n,Xt)", full_mesh
)

# dcll_plotting.plot_heating_vs_tritum(
#     heating_results90,
#     tritium_results90,
#     full_mesh,
# )


flux_results90 = dcll_plotting.get_radial_distribution(
    reshaped_data_out_90, "flux", outboard_mesh
)
tritium_results90 = dcll_plotting.get_radial_distribution(
    reshaped_data_out_90, "(n,Xt)", outboard_mesh
)
flux_resultsNat = dcll_plotting.get_radial_distribution(
    reshaped_data_out_Nat, "flux", outboard_mesh
)
tritium_resultsNat = dcll_plotting.get_radial_distribution(
    reshaped_data_out_Nat, "(n,Xt)", outboard_mesh
)

dcll_plotting.plot_flux_vs_tritum(
    flux_results90,
    tritium_results90,
    flux_resultsNat,
    tritium_resultsNat,
    outboard_mesh,
)

dcll_plotting.plot_flux_and_tbr_ratio(
    flux_results90,
    tritium_results90,
    flux_resultsNat,
    tritium_resultsNat,
    outboard_mesh,
)

dcll_plotting.plot_energy_spectrum(
    flux_inner_dict_90,
    flux_outer_dict_90,
    flux_inner_dict_nat,
    flux_outer_dict_nat,
    energy_bins,
)


# dcll_plotting.plot_h3_spectrum(
#     h3_inner, h3_outer, h3_inner_nat, h3_outer_nat, energy_bins
# )

# dcll_plotting.plot_flux_difference(
#     flux_inner_dict_90,
#     flux_outer_dict_90,
#     flux_inner_dict_nat,
#     flux_outer_dict_nat,
#     energy_bins,
# )

# dcll_plotting.plot_h3_difference(
#     h3_inner, h3_outer, h3_inner_nat, h3_outer_nat, energy_bins
# )

# flux, energy = dcll_postprocessing.integrate_hist(
#     flux_inner_dict_90, flux_outer_dict_90, energy_bins
# )

# dcll_plotting.plot_integral_hist(flux, energy)


# dcll_plotting.plot_heating_and_tritium_ratio(
#     reshaped_data90, reshaped_data60, reshaped_data30, reshaped_dataNat
# )

import os
import numpy as np
import xarray as xr
import pandas as pd
import regionmask
import glob
from cdo import Cdo
from datetime import datetime
from pathlib import Path

# =========================================================
# SETUP
# =========================================================

ESM_list = ['ACCESS-ESM1-5','CanESM5', 'IPSL-CM6A-LR', 'MPI-ESM1-2-LR', 'MIROC6']  #(Tier 1 list)
#scenario_list = ['SSP2 - Low Emissions', 'SSP2 - Medium Emissions', 'SSP3 - High Emissions', 'SSP1 - Very Low Emissions']
#scenarios_short = ['L','M','H','VL']
#scenario_list = ['SSP2 - Medium-Low Emissions', 'SSP5 - Medium-Low Emissions_a', 'SSP2 - Low Overshoot_a']
#scenarios_short = ['ML','HL','LN']
scenario_list = ['esm-flat10','esm-flat10-zec','esm-flat10-cdr']
scenarios_short = ['esm-flat10','esm-flat10-zec','esm-flat10-cdr']
quantile_list = [0.01, 0.025, 0.05, 0.33, 0.5, 0.67, 0.95, 0.975, 0.99] # 1%, 2.5%, 5%, 33%, median, 67%, 95%, 97.5%, 99%
temporal_res = 'monthly' # 'monthly' or 'annual', saves time by not making both automatically. 
land_only = True # if true, masks ocean grid-cells in regional means for better comparison with MESMER

base_dir = '/div/no-backup-nac/users/maurad/METEOR/data/FASTMIP_phase2/METEOR_emulations/'

output_dir = f'{base_dir}raw/'
aggregate_dir = f'{base_dir}aggregated/'
processed_dir = f'{base_dir}processed/'

os.makedirs(aggregate_dir, exist_ok=True)
os.makedirs(processed_dir, exist_ok=True)

# (needed for Marit's data)
# if there are mutliple versions of METEOR raw output, filter for those made after this date:
#output_dir = '/div/no-backup-nac/users/masan/METEOR/data/FASTMIP_phase2/METEOR_emulations/raw/'
#file_cutoff = datetime(2026, 6, 29).timestamp()

# =========================================================
# Some utils
# =========================================================

def add_coords(ds):
    filename = os.path.basename(ds.encoding["source"])
    esm = filename.split('_')[1]
    fair_realisation = filename.split('_')[-1].split('.')[0]
    ds = ds.expand_dims(esm=[esm], fair_realisation=[fair_realisation])
    ds = ds.rename({'realization': 'noise_realisation'})
    ds = ds.drop_vars(['tas_global', 'pr_global'])
    ds['year'] = pd.to_datetime(ds['year'].values, format="%Y")
    ds['month'] = pd.to_datetime(ds['month'].values, format="%Y%m")
    ds.coords['lat'].attrs['units'] = 'degrees_north'
    ds.coords['lon'].attrs['units'] = 'degrees_east'
    return ds

def check_esm_weights(cdo, target_grid, esm, template_ds):
    weights_file = f"{aggregate_dir}cdo_weights_{esm}_to_g025.nc"
    if not os.path.exists(weights_file):
        cdo.gencon(target_grid, input=template_ds, output=weights_file)
    return weights_file

#def regrid_file_with_weights(cdo, input_ds, esm, scenario, weights_file):
#    target_grid = '../data/FASTMIP_phase2/g025.txt'
#    tmp_out = f"{aggregate_dir}{esm}_{scenario}_tmp.nc"
#    cdo.remap(f"{target_grid},{weights_file}", input=input_ds, output=tmp_out)
#    return tmp_out

def regrid_file_with_weights(cdo, input_ds, esm, scenario, weights_file, temporal_res):
    target_grid = '../data/FASTMIP_phase2/g025.txt'
    tmp_files = []

    if temporal_res == 'annual':
        # Variables with annual time dimension
        annual_vars = [
            v for v in input_ds.data_vars
            if 'year' in input_ds[v].dims
        ]
    if temporal_res == 'monthly':
        # Variables with monthly time dimension
        monthly_vars = [
            v for v in input_ds.data_vars
            if 'month' in input_ds[v].dims
        ]
    # Regrid annual variables
    if temporal_res == 'annual' and annual_vars:
        annual_ds = input_ds[annual_vars]
        annual_tmp = f"{aggregate_dir}{esm}_{scenario}_annual_tmp.nc"
        cdo.remap(
            f"{target_grid},{weights_file}",
            input=annual_ds,
            output=annual_tmp
        )
        tmp_files.append(annual_tmp)
    # Regrid monthly variables
    if temporal_res == 'monthly' and monthly_vars:
        monthly_ds = input_ds[monthly_vars]
        monthly_tmp = f"{aggregate_dir}{esm}_{scenario}_monthly_tmp.nc"
        cdo.remap(
            f"{target_grid},{weights_file}",
            input=monthly_ds,
            output=monthly_tmp
        )
        tmp_files.append(monthly_tmp)

    # Open regridded files and merge
    regridded = xr.merge([
        xr.open_dataset(f) for f in tmp_files
    ])
    # Save final temporary file
    tmp_out = f"{aggregate_dir}{esm}_{scenario}_tmp.nc"
    regridded.to_netcdf(tmp_out)

    return tmp_out

def open_all_files(scenarios_short_list, paths, chunks=None):
    combined_ds = xr.open_mfdataset(paths, combine='nested', concat_dim='scenario', chunks=chunks)
    combined_ds = combined_ds.assign_coords(scenario=scenarios_short_list)
    return combined_ds

# adapted from mesmer/mask.py
def mask_ocean_fraction(data, threshold, x_coords="lon", y_coords="lat"):
    if np.ndim(threshold) != 0 or not 0 <= threshold <= 1:
        raise ValueError("`threshold` must be a scalar between 0 and 1 (inclusive).")

    land = regionmask.defined_regions.natural_earth_v5_0_0.land_110
    try:
        land_fraction = land.mask_3D_frac_approx(data[x_coords], data[y_coords])
    except regionmask.core.mask.InvalidCoordsError as exc:
        raise ValueError(
            "Cannot calculate a fractional land mask for irregularly spaced coordinates."
        ) from exc

    land_mask = land_fraction.squeeze(drop=True) > threshold
    if isinstance(data, xr.DataArray):
        return data.where(land_mask) if {x_coords, y_coords} <= set(data.dims) else data

    return data.assign({
        name: var.where(land_mask) if {x_coords, y_coords} <= set(var.dims) else var
        for name, var in data.data_vars.items()
    })


# calculate AR6 regional means (re-written from provided aggregate_to_regions.py).
def compute_regional_means(ds, ar6_mask, land_only=False):
    if land_only:
        ds_masked = mask_ocean_fraction(ds, threshold=1 / 3)
    else:
        ds_masked = ds
    lat = ds["lat"]
    lon = ds["lon"]
    weights = np.cos(np.deg2rad(lat))

    weighted_sum = (ds_masked * weights).groupby(ar6_mask).sum(dim=['lon', 'lat'])
    weight_sum = xr.where(ds_masked.notnull(), weights, 0).groupby(ar6_mask).sum(dim=['lon', 'lat'])
    da_ar6 = weighted_sum / weight_sum
    da_global = ds_masked.weighted(weights).mean(dim=['lon', 'lat']).expand_dims(mask=[-1])
    if land_only:
        da_global_withocean = ds.weighted(weights).mean(dim=['lon', 'lat']).expand_dims(mask=[-2])

    da_regions = xr.concat([da_ar6, da_global] + ([da_global_withocean] if land_only else []), dim="mask")

    flag_values = np.concatenate([ar6.numbers, [-1]] + ([[-2]] if land_only else []))
    flag_meanings = " ".join(ar6.names + ["GLOBAL"] + (["GLOBAL_ALL"] if land_only else []))

    da_regions["mask"].attrs = {
        "standard_name": "region",
        "flag_values": flag_values,
        "flag_meanings": flag_meanings,
    }

    return da_regions


def densify_fair(group):
    valid = group.dropna("fair_realisation", how="all")
    n = valid.sizes["fair_realisation"]
    return valid.assign_coords(fair_realisation=np.arange(n))

def scale_pr(ds, pr_clim, eps=0.1):
    pr_clim = pr_clim * 86400  # convert to mm/day
    pr_vars = [v for v in ds.data_vars if "pr" in v]
    return xr.Dataset({var: np.log10((ds[var] * 86400 + eps) / (pr_clim + eps)) for var in pr_vars})

def output_filename(var_prefix, processed_dir, aggregation, quantity, temporal_res, scenario_short_name=None, extra=None):
    scenario_label = scenario_short_name if scenario_short_name is not None else "cross-scenario"
    return (Path(processed_dir) / f"{var_prefix}_{scenario_label}_meteor_{aggregation}_{quantity}_{temporal_res}{f'_{extra}' if extra is not None else ''}.nc")

def output_exists(processed_dir, aggregation, quantity, temporal_res, scenario_short_name=None, extra=None):
    tas_file = output_filename('tas', processed_dir, aggregation, quantity, temporal_res, scenario_short_name, extra)
    pr_file = output_filename('pr', processed_dir, aggregation, quantity, temporal_res, scenario_short_name, extra)
    return tas_file.exists() and pr_file.exists()

def save_outputs(data, var_prefix, processed_dir, aggregation, quantity, temporal_res, scenario_short_name=None, extra=None):
    filename = output_filename(var_prefix, processed_dir, aggregation, quantity, temporal_res, scenario_short_name, extra)
    print(f"Writing {filename}")
    data.to_netcdf(filename, compute=True)

def calculate_and_save(comp_func, ds, processed_dir, aggregation, quantity, temporal_res, scenario_short_name=None, extra=None, **compute_kwargs):
    if output_exists(processed_dir, aggregation, quantity, temporal_res, scenario_short_name, extra=extra):
        print(f"Skipping {quantity}, {aggregation}, {temporal_res}, for scenario {scenario_short_name}: output files already exist.")
        return
    print(f"Computing {quantity} ({aggregation}).")
    compute_kwargs["temporal_res"] = temporal_res
    tas_da, pr_da = comp_func(ds, aggregation, quantity, **compute_kwargs)
    save_outputs(tas_da,'tas',processed_dir, aggregation, quantity, temporal_res, scenario_short_name, extra=extra)
    save_outputs(pr_da,'pr',processed_dir, aggregation, quantity, temporal_res, scenario_short_name, extra=extra)

# =========================================================
# FASTMIP OUTPUT CALCULATIONS
# =========================================================

# 1 Save 10 randomly selected ensemble members across both FAIR and noise realisations:
def random_subset(ds, aggregation, quantity, n, temporal_res=None):
    rng = np.random.default_rng(seed=42)
    sampled_tas = []
    sampled_pr = []

    # sample n timeseries for each esm:
    for esm in ds['esm'].values:

        ds_esm = ds.sel(esm=esm)
        #valid_mask = (ds_esm['tas'].notnull().any(dim=("time", "lat", "lon")))
        #ds_valid = ds_esm.where(valid_mask, drop=True)
        ds_valid = ds_esm.stack(
            realisation=("fair_realisation", "noise_realisation")
        )
        subset_idx = rng.choice(ds_valid.realisation.size, size=n, replace=False)
        subset = ds_valid.isel(realisation=subset_idx)
        subset = subset.reset_index("realisation")       

        sampled_tas.append(subset[['tas']])
        sampled_pr.append(subset[['pr']])

        tas = xr.concat(sampled_tas, dim='esm')
        pr = xr.concat(sampled_pr, dim='esm')

    return tas, pr


# 2, 3, 4, 5 Gridwise and regional means and quantiles by ESM, and across ESMs:
def compute_quantiles(ds, aggregation, quantity, quantile_list, ar6_mask=None, temporal_res=None):

    if quantity == 'quantiles-by-ESM':
        group_dims = ['fair_realisation', 'noise_realisation']
    elif quantity == 'quantiles-across-ESM':
        group_dims = ['fair_realisation', 'noise_realisation', 'esm']

    #re-chunk for quantile calculations
    ds = ds.chunk({dim:-1 for dim in group_dims})

    if aggregation == 'gridcell':
        mean = ds.mean(dim=group_dims).rename({'tas':'tas_mean', 'pr':'pr_mean'})
        quant = ds.quantile(quantile_list, dim=group_dims)
    elif aggregation == 'regional':
        regional_means = compute_regional_means(ds, ar6_mask, land_only=land_only)
        regional_means = regional_means.chunk({dim: -1 for dim in group_dims if dim in regional_means.dims})
        mean = regional_means.mean(dim=group_dims).rename({'tas':'tas_mean', 'pr':'pr_mean'})
        quant = regional_means.quantile(quantile_list, dim=group_dims)

    tas = xr.merge([mean['tas_mean'], quant['tas']])
    pr = xr.merge([mean['pr_mean'], quant['pr']])

    return tas, pr


# 6, 7 Gridwise and regional uncertainty decomposition per scenario:
def compute_uncertainty_per_scenario(ds, aggregation, quantity, ar6_mask=None, temporal_res=None):

    if aggregation == 'gridcell':
        ds_mean_noise = ds.mean(dim='noise_realisation')
        var_esm = ds_mean_noise.var(dim='esm').mean(dim='fair_realisation')
        var_global = ds_mean_noise.var(dim='fair_realisation').mean(dim='esm')
        var_int = ds.var(dim='noise_realisation').mean(dim=['esm', 'fair_realisation'])

    elif aggregation == 'regional':
        regional_means = compute_regional_means(ds, ar6_mask, land_only=land_only)
        regional_means_noise = regional_means.mean(dim='noise_realisation')
        var_esm = regional_means_noise.var(dim='esm').mean(dim='fair_realisation')
        var_global = regional_means_noise.var(dim='fair_realisation').mean(dim='esm')
        var_int = regional_means.var(dim='noise_realisation').mean(dim=['esm', 'fair_realisation'])

    tas = xr.Dataset({
    'var_int': var_int['tas'],
    'var_global': var_global['tas'],
    'var_esm': var_esm['tas']
    })
    pr = xr.Dataset({
    'var_int': var_int['pr'],
    'var_global': var_global['pr'],
    'var_esm': var_esm['pr']
    })

    return tas, pr


# 8, 9 Gridwise and regional uncertainty decomposition across scenarios:
def compute_uncertainty_across_scenarios(ds, aggregation, quantity, ar6_mask=None, temporal_res=None):

    if aggregation == 'gridcell':
        ds_mean_noise = ds.mean(dim='noise_realisation')    

        var_int = ds.var(dim='noise_realisation').mean(dim=['esm', 'fair_realisation', 'scenario']).compute()
        var_global = ds_mean_noise.var(dim=['fair_realisation']).mean(dim=['esm', 'scenario']).compute()
        var_esm = ds_mean_noise.var(dim=['esm']).mean(dim=['fair_realisation', 'scenario']).compute()
        var_scenario = ds_mean_noise.var(dim=['scenario']).mean(dim=['esm', 'fair_realisation']).compute()

    elif aggregation == 'regional':
        regional_means = compute_regional_means(ds, ar6_mask, land_only=land_only)
        regional_means_noise = regional_means.mean(dim='noise_realisation')

        var_int = regional_means.var(dim='noise_realisation').mean(dim=['esm', 'fair_realisation', 'scenario'])
        var_global = regional_means_noise.var(dim=['fair_realisation']).mean(dim=['esm', 'scenario']).compute()
        var_esm = regional_means_noise.var(dim=['esm']).mean(dim=['fair_realisation', 'scenario']).compute()
        var_scenario = regional_means_noise.var(dim=['scenario']).mean(dim=['esm', 'fair_realisation']).compute()

    tas = xr.Dataset({
    'var_int': var_int['tas'],
    'var_global': var_global['tas'],
    'var_esm': var_esm['tas'],
    'var_scenario': var_scenario['tas']
    })
    pr = xr.Dataset({
    'var_int': var_int['pr'],
    'var_global': var_global['pr'],
    'var_esm': var_esm['pr'],
    'var_scenario': var_scenario['pr']
    })

    return tas, pr


MONTHLY_CHUNKS = {
    "month": 120,          
    "esm": 1,
    "fair_realisation": -1,
    "noise_realisation": -1,
    "lat": 24,
    "lon": 24,
}

ANNUAL_CHUNKS = {
    "year": -1,
    "esm": 1,
    "fair_realisation": -1,
    "noise_realisation": -1,
    "lat": 48,
    "lon": 48,
}
# =========================================================
# MAIN
# =========================================================

# Regridding and combining ESM outputs is done in a separate loop per scenario to save memory, and intermediate regridded files are saved to disk to avoid having to keep all ESMs in memory at once. The final outputs are then calculated from the combined regridded files for each scenario, and saved to disk. Finally, the across-scenario outputs are calculated from the combined per-scenario files, and saved to disk.
chunks = MONTHLY_CHUNKS if temporal_res == 'monthly' else ANNUAL_CHUNKS

for scenario_short_name in scenarios_short:
# Part 1: regrid and combine all ESMs for this scenario, and save as intermediate file (skip if aggregate file already exists):
    scenario_long_name = scenario_list[scenarios_short.index(scenario_short_name)]
    #scenario_filename = f"{aggregate_dir}METEOR_{scenario_short_name}_scaledtoFAIR_combinedESMs_regridded_monthly.nc"
    scenario_filename = f"{aggregate_dir}METEOR_{scenario_short_name}_combinedESMs_regridded_monthly.nc"
    print('Starting regridding for scenario ', scenario_short_name)

    # if aggregate file already exists, skip
    if os.path.exists(scenario_filename):
        print(f"File already exists, skip making: {scenario_filename}")
        continue

    all_esms = []

    # regrid each ESM seperately, then combine per scenario
    for esm in ESM_list:

        # get list of files for this ESM and scenario:
        #esm_files = sorted(f for f in glob.glob(f"{output_dir}METEOR_{esm}_{scenario_short_name}_scaledtoFAIRens_*.nc")) #if os.path.getctime(f) > file_cutoff)
        esm_files = sorted(f for f in glob.glob(f"{output_dir}METEOR_{esm}_{scenario_short_name}_noscaling.nc"))
        print(len(esm_files), 'files found for ESM ', esm, ' and scenario ', scenario_short_name)
        if len(esm_files) > 20:
            print('Too many files found for ESM ', esm, ' and scenario ', scenario_short_name, ' (', len(esm_files), '), skipping this ESM.')
            continue
        # check for cdo weights file for this ESM, and create if it doesn't exist
        cdo = Cdo()
        target_grid = '../data/FASTMIP_phase2/g025.txt'
        template_ds = add_coords(xr.open_dataset(esm_files[0]))
        weights_file = check_esm_weights(cdo, target_grid, esm, template_ds)

        # get stacked coordinates for this esm:
        esm_ds = xr.open_mfdataset(esm_files, concat_dim='fair_realisation', combine='nested', preprocess=add_coords)
        stacked = esm_ds.stack(sample=['esm', 'fair_realisation', 'noise_realisation'])
        stacked_index = stacked['sample'].to_index()

        # re-grid and save temporary file
        esm_tmp = regrid_file_with_weights(cdo, stacked.reset_index('sample'), esm, scenario_short_name, weights_file, temporal_res)

        # open temporary file and unstack coordinates
        esm_regridded = xr.open_dataset(esm_tmp).assign_coords(sample=stacked_index).unstack('sample')
        #sample_coords = xr.Coordinates.from_pandas_multiindex(stacked_index, 'sample')
        #esm_regridded = esm_regridded.assign_coords(sample=sample_coords).unstack('sample')

        # combine all re-gridded esm datasets for the scenario
        all_esms.append(esm_regridded)

    # save combined file for this scenario, and delete temporary files
    scenario_regridded = xr.concat(all_esms, dim='esm')
    #scenario_regridded = scenario_regridded.assign_coords(time=scenario_regridded.time.dt.year).rename({'time': 'year'})
    scenario_regridded.to_netcdf(scenario_filename)

    for tmp_file in glob.glob(f"{aggregate_dir}*tmp.nc"):
        os.remove(tmp_file)

'''
for scenario_short_name in scenarios_short:
# Part 2: for each scenario, calculate the scenario-specific FastMIP outputs:
    scenario_filename = f"{aggregate_dir}METEOR_{scenario_short_name}_scaledtoFAIR_combinedESMs_regridded_{temporal_res}.nc"

    print('Starting output for scenario ', scenario_short_name)

    with xr.open_dataset(scenario_filename, chunks=chunks, cache=False) as ds_regridded:

        print(f'Making outputs at {temporal_res} temporal resolution.')
        if temporal_res == 'annual':
            ds_regridded = ds_regridded.rename({'year': 'time', 'tas_grid_annual': 'tas', 'pr_grid_annual': 'pr'})
            if 'tas_grid_monthly' in ds_regridded and 'pr_grid_monthly' in ds_regridded:
                ds_regridded = ds_regridded.drop_vars(['tas_grid_monthly', 'pr_grid_monthly'])
        elif temporal_res == 'monthly':
            ds_regridded = ds_regridded.rename({'month': 'time', 'tas_grid_monthly': 'tas', 'pr_grid_monthly': 'pr'})
            if 'tas_grid_annual' in ds_regridded and 'pr_grid_annual' in ds_regridded:
                ds_regridded = ds_regridded.drop_vars(['tas_grid_annual', 'pr_grid_annual'])
            # split time dimension into year and month:
            ds_regridded = ds_regridded.drop_vars(['year'])
            year_month = pd.MultiIndex.from_arrays([ds_regridded.time.dt.year.values, ds_regridded.time.dt.month.values], names=["year", "month"])
            ds_regridded = (ds_regridded.assign_coords(time=year_month).unstack("time"))

        else:
            raise ValueError("temporal_res must be 'monthly' or 'annual'")
        
        # scale PR to log ratio relative to baseline climatology (1980-2014) for each esm:
        for esm in ESM_list:
            print(f'scaling precipitation for ESM {esm}...')
            esm_pr_clim = xr.open_dataset(f"{aggregate_dir}{esm}_pr_clim_regridded.nc")
            pr_scaled = scale_pr(ds_regridded.sel(esm=esm), esm_pr_clim['pr_grid_annual'])
            for var in pr_scaled.data_vars:
                ds_regridded[var].loc[dict(esm=esm)] = pr_scaled[var]

        ar6=regionmask.defined_regions.ar6.land
        ar6_mask=ar6.mask(ds_regridded.lon, ds_regridded.lat)

        # get FAIR ensemble member numbers (the ensemble itself is also saved in 
        # /METEOR/data/FASTMIP_phase2/FAIR_data/ in a .pkl).
        all_fair_realisation_numbers = ds_regridded['fair_realisation'].values.astype(int)

        # 0. Check that dimension sizes are as expected.
        # TO-DO: the expected size of 'fair_realisation' dimension is hard coded to 20, this should probably be updated.     
        #if ds_regridded.sizes['fair_realisation'] > 20:
        #    print('Densifying FAIR realisation dimension')
        #    ds_regridded = ds_regridded.groupby("esm").map(densify_fair) #this was messing up the attrubutes, don't use here as is. 


        # 1. Random subset of 10 members across both FAIR and noise realisations:
        calculate_and_save(random_subset,ds_regridded,processed_dir,aggregation='gridcell',quantity='selected-realisations',temporal_res=temporal_res,scenario_short_name=scenario_short_name,n=10)
        #subset_ds = random_subset(ds_regridded, n=10)
        #save_outputs(subset_ds['tas'].to_dataset(promote_attrs=True), 'tas', processed_dir, 'gridcell', 'selected-realisations', scenario_short_name)
        #save_outputs(subset_ds['pr'].to_dataset(promote_attrs=True), 'pr', processed_dir, 'gridcell', 'selected-realisations', scenario_short_name)

        # 2. Gridwise mean and quantiles by ESM:
        quantile_info = {'quantile_list':quantile_list,'ar6_mask':ar6_mask}
        calculate_and_save(compute_quantiles,ds_regridded,processed_dir,aggregation='gridcell',quantity='quantiles-by-ESM',temporal_res=temporal_res,scenario_short_name=scenario_short_name,**quantile_info)

        #tas_da, pr_da = compute_quantiles(ds_regridded, quantile_list, 'quantiles-by-ESM', 'gridcell')
        #save_outputs(tas_da, 'tas', processed_dir, 'gridcell', 'quantiles-by-ESM', temporal_res, scenario_short_name)
        #save_outputs(pr_da, 'pr', processed_dir, 'gridcell', 'quantiles-by-ESM', temporal_res, scenario_short_name)

        # 3. Regional mean and quantiles by ESM:
        calculate_and_save(compute_quantiles,ds_regridded,processed_dir,aggregation='regional',quantity='quantiles-by-ESM',temporal_res=temporal_res,scenario_short_name=scenario_short_name,**quantile_info)
        #tas_da, pr_da = compute_quantiles(ds_regridded, quantile_list, 'quantiles-by-ESM', 'regional', ar6_mask=ar6_mask)
        #save_outputs(tas_da, 'tas', processed_dir, 'regional', 'quantiles-by-ESM', temporal_res, scenario_short_name)
        #save_outputs(pr_da, 'pr', processed_dir, 'regional', 'quantiles-by-ESM', temporal_res, scenario_short_name)

        # 4. Gridwise mean and quantiles across ESMs:
        calculate_and_save(compute_quantiles,ds_regridded,processed_dir,aggregation='gridcell',quantity='quantiles-across-ESM',temporal_res=temporal_res,scenario_short_name=scenario_short_name,**quantile_info)
        #tas_da, pr_da = compute_quantiles(ds_regridded, quantile_list, 'quantiles-across-ESM', 'gridcell')
        #save_outputs(tas_da, 'tas', processed_dir, 'gridcell', 'quantiles-across-ESM', temporal_res, scenario_short_name)
        #save_outputs(pr_da, 'pr', processed_dir, 'gridcell', 'quantiles-across-ESM', temporal_res, scenario_short_name)

        # 5. Regional mean and quantiles across ESMs:
        calculate_and_save(compute_quantiles,ds_regridded,processed_dir,aggregation='regional',quantity='quantiles-across-ESM',temporal_res=temporal_res,scenario_short_name=scenario_short_name,**quantile_info)
        #tas_da, pr_da = compute_quantiles(ds_regridded, quantile_list, 'quantiles-across-ESM', 'regional', ar6_mask=ar6_mask)
        #save_outputs(tas_da, 'tas', processed_dir, 'regional', 'quantiles-across-ESM', temporal_res, scenario_short_name)
        #save_outputs(pr_da, 'pr', processed_dir, 'regional', 'quantiles-across-ESM', temporal_res, scenario_short_name)

        # 6. Uncertainty decomposition by region:
        calculate_and_save(compute_uncertainty_per_scenario,ds_regridded,processed_dir,aggregation='regional',quantity='uncertainty',temporal_res=temporal_res,scenario_short_name=scenario_short_name,ar6_mask=ar6_mask)
        #tas_da, pr_da = compute_uncertainty_per_scenario(ds_regridded, 'regional', ar6_mask=ar6_mask)
        #save_outputs(tas_da, 'tas', processed_dir, 'regional', 'uncertainty', temporal_res, scenario_short_name)
        #save_outputs(pr_da, 'pr', processed_dir, 'regional', 'uncertainty', temporal_res, scenario_short_name)

        # 7. Uncertainty decomposition gridwise:
        calculate_and_save(compute_uncertainty_per_scenario,ds_regridded,processed_dir,aggregation='gridcell',quantity='uncertainty',temporal_res=temporal_res,scenario_short_name=scenario_short_name,ar6_mask=ar6_mask)
        #tas_da, pr_da = compute_uncertainty_per_scenario(ds_regridded, 'gridcell')
        #save_outputs(tas_da, 'tas', processed_dir, 'gridcell', 'uncertainty', temporal_res, scenario_short_name)
        #save_outputs(pr_da, 'pr', processed_dir, 'gridcell', 'uncertainty', temporal_res, scenario_short_name)


print('starting across-scenario outputs')
# Part 3: calculate FastMIP outputs across scenarios:
paths = [f"{aggregate_dir}METEOR_{scenario}_scaledtoFAIR_combinedESMs_regridded_{temporal_res}.nc" for scenario in scenarios_short]

combined_ds = open_all_files(scenarios_short, paths, chunks=chunks)

print(f'Making outputs at {temporal_res} temporal resolution.')
if temporal_res == 'annual':
    combined_ds = combined_ds.rename({'year': 'time', 'tas_grid_annual': 'tas', 'pr_grid_annual': 'pr'})
    if 'tas_grid_monthly' in combined_ds and 'pr_grid_monthly' in combined_ds:
        combined_ds = combined_ds.drop_vars(['tas_grid_monthly', 'pr_grid_monthly'])
elif temporal_res == 'monthly':
    combined_ds = combined_ds.rename({'month': 'time', 'tas_grid_monthly': 'tas', 'pr_grid_monthly': 'pr'})
    if 'tas_grid_annual' in combined_ds and 'pr_grid_annual' in combined_ds:
        combined_ds = combined_ds.drop_vars(['tas_grid_annual', 'pr_grid_annual'])
else:
    raise ValueError("temporal_res must be 'monthly' or 'annual'")

# get FAIR ensemble member numbers (the ensemble itself is also saved in 
# /METEOR/data/FASTMIP_phase2/FAIR_data/ in a .pkl).
all_fair_realisation_numbers = combined_ds['fair_realisation'].values.astype(int)

ar6=regionmask.defined_regions.ar6.land
ar6_mask=ar6.mask(combined_ds.lon, combined_ds.lat).persist()

# Check if the dimension size of combined_ds is as expected
# TO-DO: the expected size of 'fair_realisation' dimension is hard coded to 20, this should probably be updated. 
if combined_ds.sizes['fair_realisation'] > 20:
    print('Densifying FAIR realisation dimension')
    combined_ds = (combined_ds.groupby("scenario").map(lambda x: x.groupby("esm").map(densify_fair)))

# 8. Uncertainty decomposition by region, across scenarios:
calculate_and_save(compute_uncertainty_across_scenarios,combined_ds,processed_dir,aggregation='regional',quantity='across-scenario-uncertainty',temporal_res=temporal_res,scenario_short_name=None,ar6_mask=ar6_mask)
#tas_da, pr_da = compute_uncertainty_across_scenarios(combined_ds, 'regional', ar6_mask=ar6_mask)
#print('saving across-scenario uncertainty decomposition by region')
#save_outputs(tas_da, 'tas', processed_dir, 'regional', 'across-scenario-uncertainty', temporal_res, scenario_short_name=None)
#save_outputs(pr_da, 'pr', processed_dir, 'regional', 'across-scenario-uncertainty', temporal_res, scenario_short_name=None)

# 9. Uncertainty decomposition gridwise, across scenarios:
calculate_and_save(compute_uncertainty_across_scenarios,combined_ds,processed_dir,aggregation='gridcell',quantity='across-scenario-uncertainty',temporal_res=temporal_res,scenario_short_name=None,ar6_mask=ar6_mask)
#tas_da, pr_da = compute_uncertainty_across_scenarios(combined_ds, 'gridcell')
#print('saving across-scenario uncertainty decomposition gridwise')
#save_outputs(tas_da, 'tas', processed_dir, 'gridcell', 'across-scenario-uncertainty', temporal_res, scenario_short_name=None)
#save_outputs(pr_da, 'pr', processed_dir, 'gridcell', 'across-scenario-uncertainty', temporal_res, scenario_short_name=None)

'''
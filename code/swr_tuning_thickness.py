'''
SWR fine-tuning
'''

import numpy as np
import copy
from config import *
from figs_config import *
from interpmodules import helpers
import joblib
import lapy
from lapy import TriaMesh
from lapy.solver import *
import matplotlib.pyplot as plt
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
import nibabel as nb
import neuromaps.datasets
import numpy as np
import pandas as pd
import pyvista as pv
import run_wrappers
from scipy.stats import zscore
from sklearn.metrics import root_mean_squared_error
import time

def _learn_gw_regressor(X0, Y0, Yk0, bandwidth, spherical=True):
    '''
    Yk0: covariates measured at sampled location
    yk1: covariates measured at target location

    LEARN GEOGRAPHICALLY WEIGHTER REGRESSOR ONE SHOT
    REUSE REGRESSOR FOR INTERPOLATION AT EVERY POINT - MUCH faster

    OLS INITIATED AT EVERY LOCATION i ACROSS n points
    LEARN COEFFICIENTS FOR EVERY COVARIATE k ACROSS p predictors

    KERNEL BEING BISQUARE WITH ADAPTIVE NEIGHBOURHOOD FOR MAKING WEIGHTS (binary)
    
    '''

    Lon, Lat, Rho = helpers._cartesian_to_spherical(X0, unit='degrees')
    Sph = np.vstack([Lon, Lat])

    # Reformat coordinates array to make the libpysal function happy
    coords = list(zip(Sph[0,:], Sph[1,:]))
    y = Y0.reshape(-1,1)
    X = Yk0.T

    # get bandwith (aka adaptive neighbourhood size) for regressions
    if bandwidth == None:
        selector = Sel_BW(coords, y, X_loc=X, fixed=False, spherical=spherical)
        
        try:
            bandwidth = selector.search(criterion='AICc', search_method = 'golden_section') # minimize estimation error using spatial information from sampled locations
            # as opposed to CV minimizing prediction error in subsets of sampled location - not the most useful

        except np.linalg.LinAlgError:
            bandwidth = 100.0
    print(bandwidth)
    regressor = GWR(coords, y, X, bw=bandwidth, kernel='bisquare', spherical=spherical, fixed=False) # Wheeler and Paez, 2010
    
    return regressor, selector



def interpolate_SWR(X0, Y0, Yk0, x1, yk1, bandwidth=None, spherical=True, timeit=False):
    '''
    iteratively train a regressor across query points
    '''
    
    if timeit: t1 = time.time()
        
    reg, sel = _learn_gw_regressor(X0, Y0, Yk0, bandwidth, spherical=True)

    mdl = reg.fit()

    coeffs = mdl.params
    local_r2 = mdl.localR2

    scale = mdl.scale
    residuals = mdl.resid_response

    Lon, Lat, Rho = helpers._cartesian_to_spherical(x1, unit='degrees')
    Sph = np.vstack([Lon, Lat])

    # Reformat coordinates array to make the libpysal function happy
    pred_coords = np.asarray(list(zip(Sph[0,:], Sph[1,:])))

    pred_X = yk1
    pred_results = reg.predict(pred_coords, pred_X.T, scale, residuals)

    y1_interp = pred_results.predictions.flatten()
    
    if timeit: t2 = time.time(); return y1_interp, t2 - t1

    return y1_interp, coeffs, local_r2


def eigendecompose(geometry, n_modes, v0=None, seed=321):
     solver = lapy.Solver(geometry)
     evals, emodes = solver.eigs(k=n_modes, v0=v0, rng=seed)
     return evals, emodes


#--------set up--------#
#sphere_mesh = joblib.load(projdir + "/data/fsLR-4k_sphere_grf.pkl")
reduced_mesh = joblib.load(projdir + "/data/fsLR-4k_reduced-midthickness_neuromaps.pkl")
medial_wall_mask = joblib.load(projdir + "/data/fsLR-4k_midthickness_neuromaps_medial_wall_mask.pkl")
cortex_mask = np.delete(np.linspace(0, 4001, 4002, dtype = int), medial_wall_mask)
# eigendecomposition of the sphere
path = neuromaps.datasets.fetch_fslr(density = '4k')['midthickness'].L
gii = nb.load(path)

vertices=gii.darrays[0].data
faces=gii.darrays[1].data

tmesh = TriaMesh(v=vertices, t=faces)

ran=50
pct=50
n_modes=5

evals, emodes = eigendecompose(geometry = tmesh, n_modes=n_modes + 1)
emodes = emodes[cortex_mask, :]
print(evals.shape)
print(emodes.shape)

select_modes = np.linspace(1, 5, 5)

visualize=True
if visualize:
    pl = pv.Plotter(shape = (1, len(select_modes) + 1), window_size = (400*(len(select_modes) + 1), 400))

    for i in range(n_modes + 1):
        pl.subplot(0,i)
        tmp_mesh = copy.deepcopy(reduced_mesh)
        pl.add_mesh(
            tmp_mesh.rotate_z(180),
            scalars = emodes[:, i],
            cmap = bpr,
            clim = (np.percentile(emodes[:, i], 5), np.percentile(emodes[:, i], 95)),
            show_scalar_bar = True, specular = 0, diffuse = 0, ambient = 1)
        pl.add_text(f"m={str(i + 1)}", font = "courier", font_size = 10, position = "lower_edge")
        pl.camera_position = "yz"
    pl.save_graphic(projdir + "/figs/swr_reduced-midthickness_eigenmodes.svg")

#--------variography--------#
variogram=False
if variogram:
    Dist = helpers.internal_distance_matrix(tmesh.v)

    fig, axs = plt.subplots(1, len(select_modes), figsize = (len(select_modes)*4, 2))

    for i, mi in enumerate(select_modes):
        h, ev, _ = helpers.get_empirical_variogram_fast(x = emodes[:, mi], X = tmesh.v, D=Dist, nh=25)
        axs[i].scatter(h, ev, c="red", s=10)
        axs[i].set_title(f"m={str(mi)}")

    plt.tight_layout()
    plt.savefig(projdir + "/figs/swr_eigenmodes_variograms.svg")

eigen = False
go=True
if go:

    #--------data configuration--------#
    sampl = joblib.load(projdir + f"/data/sampling/fsLR-4k_reduced-midthickness_samp-fibonacci_pct-{pct}.pkl")
    kc, kv, uc, uv = sampl[1]

    data = zscore(reduced_mesh["hcps1200_thickness"])

    sparse_coords = kc[:, :, 0]
    sparse_data = data[kv.flatten().astype(int)]
    test_coords = uc[:, :, 0]

    if eigen:
        train_covariates = emodes[:, np.array(select_modes, dtype = int)][kv.flatten().astype(int)].T
        test_covariates = emodes[:, np.array(select_modes, dtype=int)][uv.flatten().astype(int)].T

    else:
        Yk0 = run_wrappers.generate_covariates(
        curr_map = "hcps1200_thickness",
        src_polydata = reduced_mesh,
        trg_polydata = reduced_mesh,
        datasource='neuromaps')[0]
        train_covariates = Yk0[:, kv.flatten().astype(int)]
        test_covariates = Yk0[:, uv.flatten().astype(int)]
    #nfolds = 5
    #Cv_pred = []
    #cv_kc, cv_ki, cv_uc, cv_ui = get_cv_splits(sparse_coords, nfolds = nfolds, rseed=321)


    args = {"X0": sparse_coords,
            "Y0": sparse_data,
            "Yk0": train_covariates,
            "x1": test_coords,
            "yk1": test_covariates
            }

    y_pred, coeffs, local_r2 = interpolate_SWR(**args)
    y_true = np.asarray(data[uv.flatten().astype(int)])

    nrmse = root_mean_squared_error(
        y_true = y_true,
        y_pred=y_pred
        ) / np.nanstd(y_true)

    print(nrmse)

    full_pred = np.zeros(reduced_mesh.n_points)
    full_pred[kv.flatten().astype(int)] = sparse_data
    full_pred[uv.flatten().astype(int)] = y_pred

    pl = pv.Plotter(shape = (1,2), window_size = (400 * 2, 400))

    pl.subplot(0, 0)
    tmp_mesh = copy.deepcopy(reduced_mesh)
    pl.add_mesh(
        tmp_mesh.rotate_z(180),
        scalars = "hcps1200_thickness",
        cmap = bpr,
        clim = (np.percentile(tmp_mesh["hcps1200_thickness"], 5), np.percentile(tmp_mesh["hcps1200_thickness"], 95)),
        specular = 0, diffuse = 0, ambient = 1)
    pl.camera_position = 'yz'
    pl.subplot(0, 1)
    tmp_mesh = copy.deepcopy(reduced_mesh)
    pl.add_mesh(
        tmp_mesh.rotate_z(180),
        scalars = full_pred,
        cmap = bpr,
        clim = (np.percentile(full_pred, 5), np.percentile(full_pred, 95)),
        specular = 0, diffuse = 0, ambient = 1)
    pl.camera_position = 'yz'
    pl.save_graphic(projdir + "/figs/rev_swr_original_neuromaps_5.svg")

    pl1 = pv.Plotter(window_size = (400, 400))

    pl1.subplot(0, 0)
    pointset = copy.deepcopy(kc[:,:,0])
    pl1.add_points(
        pv.PolyData(pointset).rotate_z(180),
        scalars = local_r2,
        cmap = "gist_yarg_r",
        **point_aes)
    pl1.add_text(f"r2")
    pl1.camera_position = "yz"
    pl1.save_graphic(projdir + "/figs/rev_swr_original_neuromaps_5_r2.svg")

    
    for mi in range(n_modes):
        pl2 = pv.Plotter(window_size = (400, 400))
        pointset = copy.deepcopy(kc[:,:,0])
        pl2.add_points(
            pv.PolyData(pointset).rotate_z(180),
            scalars = coeffs[:, mi + 1],
            cmap = "Oranges",
            clim = (np.percentile(coeffs[:, mi + 1], 5), np.percentile(coeffs[:, mi + 1], 95)),
            **point_aes)
        pl2.add_text(f"beta{mi + 1}")
        pl2.camera_position = "yz"

        pl2.save_graphic(projdir + f"/figs/rev_swr_original_neuromaps_5_coeffs_m{mi + 1}.svg")

    del tmp_mesh
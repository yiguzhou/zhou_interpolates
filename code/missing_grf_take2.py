'''
missing GRF take 2
'''
from config import *
from figs_config import *
import copy
import joblib
from interpmodules import helpers, stochastic
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import random
from scipy.spatial import KDTree
from sklearn.metrics import root_mean_squared_error

plot = True
plot_mesh = True
ran = 50
pct = 5
#--------establish comparison--------#
# load data
#sphere_mesh = joblib.load(projdir + "/data/fsLR-4k_sphere_grf.pkl")
reduced_mesh = joblib.load(projdir + "/data/fsLR-4k_reduced-midthickness_neuromaps.pkl")

# load even sample
sampl = joblib.load(projdir + f'/data/sampling/fsLR-4k_reduced-midthickness_samp-fibonacci_pct-{pct}.pkl')[1]
kc, kv, uc, uv = sampl
kv = np.array(kv)
uv = np.array(uv)
# compute empirical variogram
#vals = sphere_mesh[str(ran)]
vals = reduced_mesh["hcps1200_thickness"]
#Dist = helpers.internal_distance_matrix(sphere_mesh.points)
Dist = helpers.internal_distance_matrix(reduced_mesh.points)


h, vgm_all, N_all = helpers.get_empirical_variogram_fast(
    x=vals,
    X=reduced_mesh.points,
    D=Dist,
    nh=25)
# the whole mesh
_, vgm_samp, N_samp = helpers.get_empirical_variogram_fast(
    x=vals[kv.flatten().astype(int)],
    X=kc[:, :, 0],
    D=Dist,
    nh=25
)
# the sample

if plot:
    fig, ax = plt.subplots(figsize = (4,2))
    ax.plot(h, vgm_all, color = "r", label = "mesh", zorder = 10)
    ax.scatter(h, vgm_samp, color = "k", label = "sample")
    ax.legend()
    plt.tight_layout(); plt.show(); plt.close()

# fit a gaussian variogram model and then krige it
y_preds, y_error = stochastic.interpolate_Krige(
    X0 = kc[:, :, 0],
    Y0 = vals[kv.flatten().astype(int)],
    Dist = Dist,
    x1 = uc[:, :, 0],
    model = "gaussian",
    method='Ordinary')
print("Done kriging")

full_preds = np.zeros(sphere_mesh.n_points)
full_preds[kv.flatten().astype(int)] = vals[kv.flatten().astype(int)]
full_preds[uv.flatten().astype(int)] = y_preds

# this establishes a baseline comparison
if plot_mesh:
    pl = pv.Plotter(shape = (1, 4), window_size = (400 * 4, 400))
    
    pl.subplot(0, 0)
    tmp_mesh = copy.deepcopy(sphere_mesh); tmp_mesh.clear_data()
    pl.add_mesh(tmp_mesh, scalars = vals, cmap = bpr, **mesh_aes)
    pl.add_text(f"GRF {str(ran)}mm")
    pl.camera_position = "yz"

    pl.subplot(0, 1)
    tmp_mesh = copy.deepcopy(sphere_mesh); tmp_mesh.clear_data()
    pl.add_points(kc[:, :, 0], scalars = vals[kv.flatten().astype(int)], cmap = bpr, show_scalar_bar=False, **point_aes)
    pl.add_mesh(tmp_mesh, color = eggshell, **mesh_aes)
    pl.add_text(f"{str(pct)}%")
    pl.camera_position = "yz"

    pl.subplot(0, 2)
    pl.add_mesh(tmp_mesh, scalars = full_preds, cmap = bpr, **mesh_aes)
    pl.add_text("ok")
    pl.camera_position = "yz"

    pl.subplot(0, 3)
    pl.add_points(uc[:, :, 0], scalars = y_error, cmap = "viridis", **point_aes)
    pl.add_text("uncertainty")
    pl.camera_position = "yz"

    pl.save_graphic(projdir + "/figs/missing_grf_take2_baseline.svg")
    pl.close()

nrmse = root_mean_squared_error(
    y_pred=y_preds,
    y_true=vals[uv.flatten().astype(int)]) / np.nanstd(np.array(vals[uv.flatten().astype(int)]))
print(nrmse)

# MISSING DATA

# remove arbitrarily a chunk from the data
def gaussian_sphere(mesh_vertices, center, sigma):

    # compute gaussian weights over the spherical mesh centered around a focal vertex
    
    center = center / np.linalg.norm(center)
    mesh_vertices = mesh_vertices / np.linalg.norm(mesh_vertices, axis=1, keepdims=True) # normalize
    dot_products = np.clip(np.dot(mesh_vertices, center), -1.0, 1.0)
    angles = np.arccos(dot_products)  # Angular distances in radians

    values = np.exp(-(angles**2) / (2 * sigma**2))
    return values

tree = KDTree(sphere_mesh.points)
max_lag = np.nanmax(Dist)
spdist = tree.sparse_distance_matrix(tree, max_distance = max_lag, output_type="coo_matrix")

# within a certain radius, weigh it with a gaussian sphere
centroid = random.randint(0, sphere_mesh.n_points)
print(sphere_mesh.points[centroid])
_, nbs = tree.query(x=sphere_mesh.points[centroid], k=sphere_mesh.n_points - 1)
weights = gaussian_sphere(sphere_mesh.points, sphere_mesh.points[centroid], .5)

w = weights[kv.flatten().astype(int)]
p = w / w.sum()
np.random.seed = 321
remove = np.random.choice(kv.flatten().astype(int), size=kv.shape[0] // 5, replace=False, p=p)
print(remove)

# compute variogram (gaussian)
missing_kv = np.setdiff1d(kv.flatten().astype(int), remove, assume_unique=True)

_, vgm_missing, N_missing = helpers.get_empirical_variogram_fast(
    x=vals[missing_kv],
    X=sphere_mesh.points[missing_kv],
    D=Dist,
    nh=25
)

if plot:
    fig, ax = plt.subplots(figsize = (4,2))
    ax.plot(h, vgm_all, color = "r", label = "mesh", zorder = 10)
    ax.scatter(h, vgm_samp, color = "k", label = "sample")
    ax.scatter(h, vgm_missing, color = 'b', label = "missing")
    ax.legend()
    plt.tight_layout(); plt.show()

# krige it
y_missing_preds, y_missing_error = stochastic.interpolate_Krige(
    X0=sphere_mesh.points[missing_kv],
    Y0=vals[missing_kv],
    Dist=Dist,
    x1=uc[:, :, 0],
    model="gaussian",
    method="Ordinary"
)

full_missing_preds = np.zeros(sphere_mesh.n_points)
full_missing_preds[kv.flatten().astype(int)] = vals[kv.flatten().astype(int)]
full_missing_preds[uv.flatten().astype(int)] = y_missing_preds

if plot_mesh:
    pl = pv.Plotter(shape = (1, 4), window_size = (400 * 4, 400))
    
    pl.subplot(0, 0)
    tmp_mesh = copy.deepcopy(sphere_mesh); tmp_mesh.clear_data()
    pl.add_mesh(tmp_mesh, scalars = vals, cmap = bpr, **mesh_aes)
    pl.add_text(f"GRF {str(ran)}mm")
    pl.camera_position = "yz"

    pl.subplot(0, 1)
    pl.add_points(sphere_mesh.points[missing_kv], scalars = vals[missing_kv], cmap = bpr, show_scalar_bar=False, **point_aes)
    pl.add_mesh(tmp_mesh, color = eggshell, **mesh_aes)
    pl.add_text(f"{str(pct)}%")
    pl.camera_position = "yz"

    pl.subplot(0, 2)
    tmp_mesh = copy.deepcopy(sphere_mesh); tmp_mesh.clear_data()
    pl.add_mesh(tmp_mesh, scalars = full_missing_preds, cmap = bpr, **mesh_aes)
    pl.add_text("ok")
    pl.camera_position = "yz"

    pl.subplot(0, 3)
    pl.add_points(uc[:, :, 0], scalars = y_missing_error, cmap = "viridis", **point_aes)
    pl.add_text("uncertainty")
    pl.camera_position = "yz"

    pl.save_graphic(projdir + "/figs/missing_grf_take2.svg")
    pl.close()


nrmse = root_mean_squared_error(
    y_pred=y_missing_preds,
    y_true=vals[uv.flatten().astype(int)]) / np.nanstd(np.array(vals[uv.flatten().astype(int)]))
print(nrmse)

# gradually make the sphere smaller? do this locally on justine's computer
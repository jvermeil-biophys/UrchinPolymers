# -*- coding: utf-8 -*-
"""
Created on Tue Nov 23 16:50:16 2021
@authors: Joseph Vermeil

Toolbox_AutoTrackmate.py - DESCRIPTION

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

# %% Imports

import os
import sys
import json
import tifffile
import alphashape

import numpy as np
import pandas as pd
import trackpy as tp
import skimage as skm
import seaborn as sns
import matplotlib as mpl
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw
from scipy.spatial import Delaunay
from scipy.signal import savgol_filter

from shapely.geometry import Polygon, MultiPoint

# %% Imports 2

# For Jessica
# Path_Fiji = "C:\\Users\\Admin\\Desktop\\Fiji-stable.app"
# Path_JAVA_HOME = "C:\\Users\\Admin\\miniconda3\\envs\\pyimagej-env\\Library\\lib\\jvm"

# For Joseph
Path_Fiji = "C:\\Users\\Utilisateur\\Desktop\\Fiji-stable.app"
Path_JAVA_HOME = "C:\\Users\\Utilisateur\\miniforge3\\envs\\pyimagej-env\\Library\\lib\\jvm"

os.environ["JAVA_HOME"] = Path_JAVA_HOME

import imagej
import scyjava as sj

# initialize ImageJ
sj.config.add_options('-Xmx12g') # Digits are the amount of RAM assigned
ij = imagej.init(Path_Fiji, add_legacy=False)

print(f"ImageJ version: {ij.getVersion()}") # Should return: ImageJ version: 2.16.0/1.54p
# If it returns: ImageJ version: 2.16.0/Inactive -> restart the kernel

# %% Microscope scales

# LEICA
PixPerUm_10X_Leica = 1.1
PixPerUm_20X_Leica = 2.203
PixPerUm_40X_Leica = 4.292
UmPerPix_10X_Leica = 1/PixPerUm_10X_Leica
UmPerPix_20X_Leica = 1/PixPerUm_20X_Leica
UmPerPix_40X_Leica = 1/PixPerUm_40X_Leica

# X1 (NIKON1)
PixPerUm_20X_X1 = 3.7
PixPerUm_40X_X1 = 7.5
PixPerUm_60X_X1 = 11.2
PixPerUm_100X_X1 = 18.3
UmPerPix_20X_X1 = 1/PixPerUm_20X_X1
UmPerPix_40X_X1 = 1/PixPerUm_40X_X1
UmPerPix_60X_X1 = 1/PixPerUm_60X_X1
UmPerPix_100X_X1 = 1/PixPerUm_100X_X1

# NIKON2
PixPerUm_10X_Nikon2 = 1.55
PixPerUm_20X_Nikon2 = 3.08445
PixPerUm_40X_Nikon2 = 6.1
PixPerUm_100X_Nikon2 = 15.3
UmPerPix_10X_Nikon2 = 1/PixPerUm_10X_Nikon2
UmPerPix_20X_Nikon2 = 1/PixPerUm_20X_Nikon2
UmPerPix_40X_Nikon2 = 1/PixPerUm_40X_Nikon2
UmPerPix_100X_Nikon2 = 1/PixPerUm_100X_Nikon2

# W1 (NIKON3)
PixPerUm_20X_W1 = 3.086
PixPerUm_40X_W1 = 6.135
PixPerUm_60X_W1 = 9.26
PixPerUm_100X_W1 = 15.601
UmPerPix_20X_W1 = 1/PixPerUm_20X_W1
UmPerPix_40X_W1 = 1/PixPerUm_40X_W1
UmPerPix_60X_W1 = 1/PixPerUm_60X_W1
UmPerPix_100X_W1 = 1/PixPerUm_100X_W1


# %% Graphic settings

palette_Set2 = sns.color_palette("Set2")
cL_Set2 = palette_Set2.as_hex()

palette_Set1 = sns.color_palette("Set1")
cL_Set1 = palette_Set1.as_hex()[:-1]

cL_Set12 = cL_Set1 + cL_Set2
cL_Set21 = cL_Set2 + cL_Set1

NORMAL  = '\033[1;0m'
RED  = '\033[0;31m' # red
GREEN = '\033[1;32m' # green
ORANGE  = '\033[0;33m' # orange
BLUE  = '\033[0;36m' # blue
CYAN  = '\033[1;36m' # cyan
YELLOW = '\033[1;33m' # yellow
PURPLE = '\033[1;35m' # purple
GREY = '\033[1;30m'
DARKGREEN = '\033[0;32m' # green
BRIGHTRED = '\033[1;31m' # red
BRIGHTORANGE = '\033[1;33m' # orange
DARKPURPLE = '\033[1;35m' # purple

def setGraphicOptions(mode = 'screen', palette = 'Set2', colorList = cL_Set21):
    if mode == 'screen':
        SMALLER_SIZE = 10
        SMALL_SIZE = 12
        MEDIUM_SIZE = 14
        BIGGER_SIZE = 16
    if mode == 'screen_big':
        SMALLER_SIZE = 12
        SMALL_SIZE = 14
        MEDIUM_SIZE = 16
        BIGGER_SIZE = 20
    elif mode == 'print':
        SMALLER_SIZE = 8
        SMALL_SIZE = 10
        MEDIUM_SIZE = 11
        BIGGER_SIZE = 12
        
    plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALLER_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALLER_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALLER_SIZE)    # legend fontsize
    plt.rc('figure', titlesize=MEDIUM_SIZE)  # fontsize of the figure title
    
    sns.set_palette(sns.color_palette(palette))
    mpl.rcParams['axes.prop_cycle'] = mpl.cycler(color=colorList) 




# %% Base subfunctions


def list2json(L, filePath):
    L = list(L)
    with open(filePath, 'w') as fp:
        json.dump(L, fp, indent=4)
        

def json2list(filePath):
    with open(filePath, 'r') as fp:
        L = json.load(fp)
    L = list(L)
    return(L)


def findFirst(x, A):
    """
    Find first occurence of x in array A, in a VERY FAST way.
    If you like weird one liners, you will like this function.
    """
    idx = (A==x).view(bool).argmax()
    return(idx)


def tiff_inspect(filepath):
    with tifffile.TiffFile(filepath) as tif:
        series = tif.series[0]  # first series
        shape = series.shape
        dtype = series.dtype
    return(shape, dtype)


def load_stack_region(filepath, time_indices=None, x_slice=None, y_slice=None):
    """
    Load a cropped region of a 3D TIFF (X, Y, time) with minimal memory usage.

    Parameters
    ----------
    filename : str
        Path to the TIFF file.
    time_indices : list[int] or slice, optional
        Which time points to load. Default = all.
    x_slice : slice, optional
        Cropping along X dimension (cols).
    y_slice : slice, optional
        Cropping along Y dimension (rows).

    Returns
    -------
    numpy.ndarray
        Cropped stack with shape (T, Y, X).
    """
    
    with tifffile.TiffFile(filepath) as tif:
        series = tif.series[0]   # the first image series
        pages = series.pages
        firstFrame = pages[0]
        if time_indices is None:
            time_indices = range(0, len(pages))
        if x_slice is None:
            x_slice = slice(0, firstFrame.shape[1])
        if y_slice is None:
            y_slice = slice(0, firstFrame.shape[0])

        # Collect requested frames without loading everything
        cropped_stack = []
        for i in time_indices:
            page = pages[i]
            arr = page.asarray()[y_slice, x_slice]  # crop directly
            cropped_stack.append(arr)

        return(np.stack(cropped_stack, axis=0))


def contour_to_mask(shape, contour):
    """
    Adapted from https://stackoverflow.com/questions/3654289/scipy-create-2d-polygon-mask
    """
    nY, nX = shape
    poly = np.round(contour[:,::-1], 0).astype(int).tolist()
    poly = [(p[0], p[1]) for p in poly[:]] + [(poly[0][0], poly[0][1])]
    Im0 = Image.new('L', (nX, nY), 0)
    ImageDraw.Draw(Im0).polygon(poly, outline=1, fill=1)
    mask = np.array(Im0).astype(bool)
    return(mask)


def mask_to_contour(mask, keep_only_longest_contour = True):
    FoundContours = skm.measure.find_contours(mask, 0.5)
    if keep_only_longest_contour:
        if len(FoundContours) == 1:
            FoundContours = FoundContours[0]
        else:
            L = [len(c) for c in FoundContours]
            im = np.argmax(L)
            FoundContours = FoundContours[im]
            
    return(FoundContours)




# %% 1. Tracking ROIs Subfunctions

def make_NbYolkCell_contour_and_mask(img, PixPerUm,
                                     mode = 'dark_background', 
                                     buffer_um = 0,
                                     keep_only_largest = False,
                                     exclude_on_edges = True,
                                     PLOT = False):
    nT, nY, nX = img.shape
    k_th = 1.0
    
    if mode == 'dark_background':
        img_proj = np.max(img, axis = 0)
        th1 = skm.filters.threshold_li(img_proj) * k_th
        img_bin = (img_proj > th1)
        
    elif mode == 'light_background':
        img_proj = np.min(img, axis = 0)
        th1 = skm.filters.threshold_li(img_proj) * k_th
        img_bin = (img_proj < th1)
    
    if exclude_on_edges:
        img_bin = skm.segmentation.clear_border(img_bin)
    
    img_bin = ndi.binary_opening(img_bin, iterations = 5)
    img_bin = ndi.binary_fill_holes(img_bin)
    
    # Get contours from first mask
    FoundContours = skm.measure.find_contours(img_bin, 0.5)
    if keep_only_largest:
        FoundContours = [FoundContours[np.argmax([len(c) for c in FoundContours])]]
    
    # Get additionnal contours by "erroding" the mask
    N_it = 2
    MoreContours = FoundContours[:]
    for k in range(N_it):
        img_bin_bis = ndi.binary_erosion(img_bin, iterations=k+1)
        MoreContours += skm.measure.find_contours(img_bin_bis, 0.5)

    # Concatenating all contours from MoreContours gives a "thick" contour
    concat_contours = np.concatenate(MoreContours)
    # points = MultiPoint(concat_contours[:,::-1])
    # x_ch, y_ch = points.convex_hull.exterior.xy
    
    # Run the alpha shape
    # PixPerUm is the scale in Pix Per Um
    # 20x -> 2.2 ; 40x -> 4.5 ; 60x -> 9.2
    # -> One cell is more pixels at 60x than 20x
    
    # ALPHA sets the size of the "smoothing circle"
    # R = 1/ALPHA -> High alpha = high def; Low alpha = crude def
    
    # Need to check with other images
    
    R = PixPerUm # Radius of 1 µm
    ALPHA = 1/R
    alpha_shape = alphashape.alphashape(concat_contours[:,::-1], ALPHA)
    x_as, y_as = alpha_shape.exterior.xy
    Contour_alpha = np.array([y_as, x_as]).T
    
    inner_shape = alpha_shape.buffer(- buffer_um * PixPerUm)
    x_is, y_is = inner_shape.exterior.xy
    Contour_inner = np.array([y_is, x_is]).T
    
    Mask_inner = contour_to_mask((nY, nX), Contour_inner)
    
    
    if PLOT:
        fig, axes = plt.subplots(2, 2, figsize=(8, 8), sharex=True, sharey=True)
        axes_f = axes.flatten()
        
        ax = axes_f[0]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(img_proj, cmap='gray')
        
        ax = axes_f[1]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(img_bin, cmap='gray')
        for c in FoundContours:
            ax.plot(c[:, 1], c[:, 0], lw=1)
        # ax.plot(x_ch, y_ch, lw=1)
            
        ax = axes_f[2]
        ax.set_aspect('equal', adjustable='box')
        for c in MoreContours:
            ax.plot(c[:, 1], c[:, 0], lw=1)
            
        ax = axes_f[3]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(Mask_inner, cmap='gray')
        
        for i in [0, 1, 2, 3]:
            ax = axes_f[i]
            ax.set_aspect('equal', adjustable='box')
            ax.plot(Contour_alpha[:, 1], Contour_alpha[:, 0], color='red', lw='0.75')
            ax.plot(Contour_inner[:, 1], Contour_inner[:, 0], color='cyan', lw='0.75')
            # ax.plot(x_is, y_is, lw='0.75')
        
        # list_geoms = list(alpha_shape.geoms)
        # for poly in list_geoms:
        #     x_as, y_as = poly.exterior.xy
        #     ax.plot(x_as, y_as, lw='0.75')
        
        plt.show()
        
    return(Contour_inner, Mask_inner)



def make_NbYolkPronucleus_contour_and_mask(img, PixPerUm,
                                           Contour_cell, Mask_cell,
                                           mode = 'dark_background', 
                                           buffer_pix = 3,
                                           PLOT = False):

    # Contour_inner = Contour_cell
    Mask_inner = Mask_cell
    
    # ---
    
    # k_th = 0.9
    nT, nY, nX = img.shape
    th_fun = skm.filters.threshold_otsu
    Mask_inner_f = Mask_inner.flatten()
    
    step = nT//10
    img_masked = img[::step] * Mask_inner
    img_bin = np.zeros_like(img_masked)
    
    if mode == 'dark_background':
        for k, im in enumerate(img_masked):
            im_f = im.flatten()
            th1 = th_fun(im_f[Mask_inner_f]) # * k_th
            img_bin[k] = (im < th1)
            img_bin[k] = ndi.binary_opening(img_bin[k], iterations = 2)
    elif mode == 'bright_background':
        for k, im in enumerate(img_masked):
            im_f = im.flatten()
            th1 = th_fun(im_f[Mask_inner_f]) # * k_th
            img_bin[k] = (im > th1)
            img_bin[k] = ndi.binary_opening(img_bin[k], iterations = 2)
    
    img_bin = np.median(img_bin, axis = 0)
    img_bin = ndi.binary_opening(img_bin, iterations = 10)
    img_bin = ndi.binary_dilation(img_bin, iterations = 1)
    
    img_label, num_features = ndi.label(img_bin)
    properties = ['label', 'area', 'perimeter']
    df = pd.DataFrame(skm.measure.regionprops_table(img_label, img_bin, properties = properties))
    df['circularity'] = 4*np.pi*df['area']/(df['perimeter']**2)
    df = df[df['area'] > 6000]
    df = df[df['area'] < 15000]
    df = df[df['circularity'] > 0.55]

    if len(df) > 0:
        df = df.sort_values(by='area', ascending=False)
        best_label = df['label'].to_numpy()[0]
        mask_pronuc = (img_label == best_label)
        mask_pronuc = ndi.binary_dilation(mask_pronuc, iterations = buffer_pix)
        contour_pronuc = skm.measure.find_contours(mask_pronuc, 0.5)[0]
    else:
        mask_pronuc = None
        contour_pronuc = None
        

    if PLOT:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
        axes_f = axes.flatten()
        
        ax = axes_f[0]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(img[0], cmap='gray')
        if not (contour_pronuc is None):
            ax.plot(contour_pronuc[:,1], contour_pronuc[:,0], 'r-')
        
        ax = axes_f[1]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(img_bin, cmap='gray')
        
        if not (mask_pronuc is None):
            ax = axes_f[2]
            ax.set_aspect('equal', adjustable='box')
            ax.imshow(mask_pronuc, cmap='gray')
        
        plt.show()
    
    return contour_pronuc, mask_pronuc



def update_masks(yx, L, total_mask, allowed_mask, NyNx, 
                 force_distribution = False):
    Ny, Nx = NyNx
    y, x = yx
    y1, x1 = y+L, x+L   
    y0, x0 = y-L, x-L
    total_mask[y:y1, x:x1] = False
    
    y1, x1 = min(y1, Ny), min(x1, Nx)
    y0, x0 = max(y0, 0), max(x0, 0)
    allowed_mask[y0:y1, x0:x1] = False
    
    if force_distribution:
        allowed_mask[int(y-L/2):int(y+L/2), :] = False
        allowed_mask[:, int(x-L/2):int(x+L/2)] = False
    
    return(total_mask, allowed_mask)


def get_N_random_square_ROIs_in_cell_SLOW(mask, L, N, 
                                     excluded_mask=None,
                                     force_distribution = False,
                                     seed=None, PLOT = False):
    Ny, Nx = mask.shape
    total_mask = mask.astype(bool)
    
    if not (excluded_mask is None):
        total_mask = total_mask & (~excluded_mask)
    else:
        total_mask = total_mask
    
    kernel = np.zeros((L*2 - 1, L*2 - 1), dtype=bool)
    kernel[L:, L:] = True
    
    allowed_mask = ndi.binary_erosion(total_mask, structure=kernel, iterations=1)
    # allowed_mask = cv2.erode(total_mask, kernel, iterations=1)
    
    if PLOT:
        fig, axes = plt.subplots(1, N+1, figsize=((N+1)*3, 3.5))
        ax = axes[0]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(total_mask*0.5 + allowed_mask*0.5, 
                  cmap='gray', vmin=0, vmax=1)
    
    list_rois = []
    
    for k in range(N):
    
        coords = np.argwhere(allowed_mask)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, coords.shape[0], 1, dtype=int)
        
        y0, x0 = coords[idx,:][0]
        y1, x1 = y0+L, x0+L
        list_rois.append([[int(y0), int(x0)], 
                          [int(y1), int(x1)]])
        
        # total_mask[y0:y1, x0:x1] = False
        # erroded_mask = ndi.binary_erosion(total_mask, structure=kernel, iterations=1)
        
        total_mask, allowed_mask = update_masks((y0, x0), L, 
                                                total_mask, allowed_mask, (Ny, Nx),
                                                force_distribution = force_distribution)
    
        if PLOT:
            ax = axes[k+1]
            ax.set_aspect('equal', adjustable='box')
            ax.imshow(total_mask*0.5 + allowed_mask*0.5, 
                      cmap='gray', vmin=0, vmax=1)
            for roi in list_rois:
                y0, x0 = roi[0]
                ax.plot([x0-0.5], [y0-0.5], 'ro', markersize=2)
                rect = mpl.patches.Rectangle((x0-0.5, y0-0.5), L, L,
                                             facecolor='None', edgecolor='g')
                ax.add_patch(rect)

    if PLOT:
        plt.show()
    
    return(list_rois)



def _allowed_corners(total_mask, L):
    """allowed[y, x] is True iff total_mask[y:y+L, x:x+L] is entirely True
    (and the square fits inside the image). Uses an integral image, so the
    cost does not depend on L."""
    Ny, Nx = total_mask.shape
    allowed = np.zeros((Ny, Nx), dtype=bool)
    if L > Ny or L > Nx:
        return allowed
    S = np.zeros((Ny + 1, Nx + 1), dtype=np.int64)
    S[1:, 1:] = total_mask.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
    box = S[L:, L:] - S[:-L, L:] - S[L:, :-L] + S[:-L, :-L]
    allowed[:Ny - L + 1, :Nx - L + 1] = (box == L * L)
    return allowed
 
 
def get_N_random_square_ROIs_in_cell_FAST(mask, L, N,
                                     excluded_mask=None,
                                     force_distribution=False,
                                     seed=None, PLOT=False):
    Ny, Nx = mask.shape
 
    total_mask = mask.astype(bool)          # copy: never modify the caller's mask
    if excluded_mask is not None:
        total_mask &= ~excluded_mask.astype(bool)
 
    allowed_mask = _allowed_corners(total_mask, L)
 
    rng = np.random.default_rng(seed)       # created once, not at every iteration
 
    if PLOT:
        fig, axes = plt.subplots(1, N + 1, figsize=((N + 1) * 3, 3.5))
        ax = axes[0]
        ax.set_aspect('equal', adjustable='box')
        ax.imshow(total_mask * 0.5 + allowed_mask * 0.5,
                  cmap='gray', vmin=0, vmax=1)
 
    list_rois = []
 
    for k in range(N):
        candidates = np.flatnonzero(allowed_mask)
        if candidates.size == 0:
            raise ValueError(f"No room left for ROI {k + 1}/{N} (L={L}).")
        y0, x0 = divmod(int(candidates[rng.integers(candidates.size)]), Nx)
        y1, x1 = y0 + L, x0 + L
        list_rois.append([[y0, x0], [y1, x1]])
 
        if force_distribution:
            total_mask, allowed_mask = update_masks((y0, x0), L,
                                                    total_mask, allowed_mask, (Ny, Nx),
                                                    force_distribution=True)
        else:
            # Local update, O(L^2): remove the ROI's pixels, and forbid every
            # corner whose LxL square would overlap them.
            total_mask[y0:y1, x0:x1] = False
            allowed_mask[max(0, y0 - L + 1):y1, max(0, x0 - L + 1):x1] = False
 
        if PLOT:
            ax = axes[k + 1]
            ax.set_aspect('equal', adjustable='box')
            ax.imshow(total_mask * 0.5 + allowed_mask * 0.5,
                      cmap='gray', vmin=0, vmax=1)
            for (ry0, rx0), _ in list_rois:
                ax.plot([rx0 - 0.5], [ry0 - 0.5], 'ro', markersize=2)
                ax.add_patch(mpl.patches.Rectangle((rx0 - 0.5, ry0 - 0.5), L, L,
                                                   facecolor='None', edgecolor='g'))
 
    if PLOT:
        plt.show()
 
    return list_rois


# %% 2. TrackMate Subfunctions

def import_TrackMate_tracks(filepath):
    """
    Parse a TrackMate XML file and return list of tracks.
    Each track: numpy array [t, x, y].
    """
    tree = ET.parse(filepath)
    root = tree.getroot()
    tracks = []
    for particle in root.findall('particle'):
        L = []
        for detection in particle.iter("detection"):
            # print(detection)
            # ID = int(spot.attrib["ID"])
            t = float(detection.attrib["t"])
            x = float(detection.attrib["x"])
            y = float(detection.attrib["y"])
            L.append([t, x, y])
        tracks.append(np.array(L))
    return(tracks)


def export_as_TrackMate_tracks(tracks,
                               filepath,
                               spaceUnits="pixels",
                               frameInterval=1.0,
                               timeUnits="frames",
                               generationDateTime=None,
                               from_version="TrackMate v7.14.0"):
    """
    Export a list of particle tracks to a TrackMate-style XML file.

    Parameters
    ----------
    tracks : list of numpy.ndarray
        Each array has shape (N, 3), with columns [t, x, y].
    filepath : str
        Output XML file path.
    spaceUnits : str
        Spatial units, e.g. "pixels" or "microns".
    frameInterval : float
        Time interval between frames.
    timeUnits : str
        Time units, e.g. "frames" or "seconds".
    generationDateTime : str or None
        Date/time string for the XML header.
    from_version : str
        TrackMate version string for the XML header.
    """

    if generationDateTime is None:
        generationDateTime = ""

    # Root element
    root = ET.Element("Tracks",
        {
            "nTracks": str(len(tracks)),
            "spaceUnits": str(spaceUnits),
            "frameInterval": str(frameInterval),
            "timeUnits": str(timeUnits),
            "generationDateTime": str(generationDateTime),
            "from": str(from_version),
        })

    # Add each particle and its detections
    for track in tracks:
        track = np.asarray(track)

        if track.size == 0:
            particle = ET.SubElement(root, "particle", {"nSpots": "0"})
            continue

        if track.ndim != 2 or track.shape[1] != 3:
            raise ValueError("Each track must be a 2D array with columns [t, x, y].")

        particle = ET.SubElement(
            root,
            "particle",
            {"nSpots": str(len(track))}
        )

        for t, x, y in track:
            ET.SubElement(
                particle,
                "detection",
                {
                    "t": str(t),
                    "x": str(x),
                    "y": str(y),
                    "z": "0.0",
                })

    # Pretty-print the XML with indentation
    ET.indent(root, space="  ")

    # Write XML to disk
    tree = ET.ElementTree(root)
    tree.write(
        filepath,
        encoding="UTF-8",
        xml_declaration=True
    )



def run_TrackMate(imp, xmlPath, PixPerUm,  # tif_file
                 ROI = None,
                 RADIUS_UM = 1.0, 
                 THRESH_SPOT_QLT = 1.0,
                 THRESH_LINK_UM = 0.2, 
                 THRESH_MIN_DURATION = 40,
                 ):
    
    # imp = ij.py.to_imageplus(tif_file)
    dims = imp.getDimensions() # default order: XYCZT
    print(dims)
    
    if dims[4] == 1:
        print('need to change order')
        imp.setDimensions(dims[4], dims[3], dims[2])
        
    dims = imp.getDimensions() # default order: XYCZT
    # print(dims)
    
    
    # print(f" dims: {tif_file.dims if hasattr(tif_file, 'dims') else 'N/A'}")
    
    File = sj.jimport('java.io.File')
    Model = sj.jimport('fiji.plugin.trackmate.Model')
    Settings = sj.jimport('fiji.plugin.trackmate.Settings')
    TrackMate = sj.jimport('fiji.plugin.trackmate.TrackMate')
    FeatureFilter = sj.jimport('fiji.plugin.trackmate.features.FeatureFilter')
    LAPUtils = sj.jimport('fiji.plugin.trackmate.tracking.jaqaman.LAPUtils')
    # SelectionModel = sj.jimport('fiji.plugin.trackmate.SelectionModel')
    Logger = sj.jimport('fiji.plugin.trackmate.Logger')
    # DisplaySettingsIO = sj.jimport('fiji.plugin.trackmate.gui.displaysettings.DisplaySettingsIO')
    # HyperStackDisplayer = sj.jimport('fiji.plugin.trackmate.visualization.hyperstack.HyperStackDisplayer')
    
    LogDetectorFactory = sj.jimport('fiji.plugin.trackmate.detection.LogDetectorFactory')
    # DogDetectorFactory = sj.jimport('fiji.plugin.trackmate.detection.DogDetectorFactory')
    SparseLAPTrackerFactory = sj.jimport('fiji.plugin.trackmate.tracking.jaqaman.SparseLAPTrackerFactory')
    
    TrackAnalyzerProvider = sj.jimport('fiji.plugin.trackmate.providers.TrackAnalyzerProvider')
    FeatureFilter = sj.jimport('fiji.plugin.trackmate.features.FeatureFilter')
    
    # TmXmlWriter = sj.jimport('fiji.plugin.trackmate.io.TmXmlWriter')
    # CSVExporter = sj.jimport('fiji.plugin.trackmate.io.CSVExporter')
    # TrackTableView = sj.jimport('fiji.plugin.trackmate.visualization.table.TrackTableView')
    ExportTracksToXML = sj.jimport('fiji.plugin.trackmate.action.ExportTracksToXML')
    
    # from fiji.plugin.trackmate.io import TmXmlWriter
    # from fiji.plugin.trackmate.io import CSVExporter
    # from fiji.plugin.trackmate.visualization.table import TrackTableView
    # from fiji.plugin.trackmate.action import ExportTracksToXML
    

    # Initiate
    model = Model()
    # model.setLogger(Logger.IJ_LOGGER)
    model.setLogger(Logger.DEFAULT_LOGGER)
    
    settings = Settings(imp)

    RADIUS = PixPerUm * RADIUS_UM
    THRESH_LINK = PixPerUm * THRESH_LINK_UM
    
    # if ROI is not None:
    #     Roi = sj.jimport('ij.gui.Roi')
    #     x0, y0 = ROI[0]
    #     x1, y1 = ROI[1]
    #     x = min(x0, x1)
    #     y = min(y0, y1)
    #     width = abs(x1 - x0)
    #     height = abs(y1 - y0)
    #     # settings.roi = Roi(
    #     #     int(x), int(y), int(width), int(height)
    #     # )
    #     settings.setRoi(Roi(int(x), int(y), int(width), int(height)))
        
    # Configure detector
    settings.detectorFactory = LogDetectorFactory()
    settings.detectorSettings = {
        'DO_SUBPIXEL_LOCALIZATION' : True,
        'RADIUS' : RADIUS,
        'TARGET_CHANNEL': ij.py.to_java(1),
        'DO_MEDIAN_FILTERING': False,
        'THRESHOLD': THRESH_SPOT_QLT # 0.01
    }
    
    # Configure tracker   
    settings.trackerFactory = SparseLAPTrackerFactory()
    settings.trackerSettings = LAPUtils.getDefaultSegmentSettingsMap()
    settings.trackerSettings['LINKING_MAX_DISTANCE'] = THRESH_LINK
    settings.trackerSettings['ALLOW_GAP_CLOSING'] = False
    settings.trackerSettings['GAP_CLOSING_MAX_DISTANCE'] = 1.0
    settings.trackerSettings['MAX_FRAME_GAP'] = ij.py.to_java(0)
    
    # Configure filtering
    
    # settings.addAllAnalyzers()
    trackAnalyzerProvider = TrackAnalyzerProvider()
    for key in trackAnalyzerProvider.getKeys():
        print(key)
        settings.addTrackAnalyzer(trackAnalyzerProvider.getFactory(key))
    
    filter1 = FeatureFilter('TRACK_DURATION', THRESH_MIN_DURATION, True)
    settings.addTrackFilter(filter1)
    
    # Run the model
    trackmate = TrackMate(model, settings)
    ok = trackmate.checkInput()
    if not ok:
        sys.exit(str(trackmate.getErrorMessage()))
    
    ok = trackmate.process()
    if not ok:
        sys.exit(str(trackmate.getErrorMessage()))
    
    model.getLogger().log('Found ' + str(model.getTrackModel().nTracks(True)) + ' tracks.')
    
    simple_xml_file = File(xmlPath)
    ExportTracksToXML.export(model, settings, simple_xml_file)
    
    

def pretreat_and_track_NbYolk(tifPath, rawTrackName, dstDir, PixPerUm, 
                              Dict_TrackMate_Settings = None,
                              time_indices = None, ROI_MODE = 'Square ROIs', 
                              ROI = None, Mask_cell = None, mask_buffer_um = 0.0, 
                              correct_on_edges_buffer_um = 0,
                              PLOT = False, SHOWPLOT = False, SAVEPLOT = False):
    
    srcDir, tifName = os.path.split(tifPath)
    rawTrackPath = os.path.join(dstDir, rawTrackName)
    
    shape, dtype = tiff_inspect(tifPath)
    nT = shape[0]
    
    if ROI is not None:
        y0, x0 = ROI[0]
        y1, x1 = ROI[1]
        xroi = min(x0, x1)
        yroi = min(y0, y1)
        width = abs(x1 - x0)
        height = abs(y1 - y0)
        x_slice=slice(int(xroi), int(xroi + width))
        y_slice=slice(int(yroi), int(yroi + height))
        
    else:
        x_slice=None
        y_slice=None    
    
    image = load_stack_region(tifPath, time_indices=time_indices, 
                                   x_slice=x_slice, y_slice=y_slice)
    
    # nT = 400
    # image = ufun.load_stack_region(tifPath, time_indices=range(0, nT), 
    #                                x_slice=x_slice, y_slice=y_slice)
    
    if Mask_cell is None:
        pass
    else:
        mask_buffer_pix = round(mask_buffer_um * PixPerUm)
        Mask_cell = ndi.binary_erosion(Mask_cell, iterations=mask_buffer_pix)
        image = image * Mask_cell
    
    
    # Pretreatments
    for t in range(nT):
        k = 3
        # image[t] = cv2.medianBlur(image[t], k)
        image[t] = ndi.median_filter(image[t], size=(k, k))
    image_0 = image[0,:,:]
    

    # Update TrackMate settings
    Dict_TrackMate_Settings_DEFAULTS = {
        'RADIUS_UM' : 1.0, 
        'THRESH_SPOT_QLT' : 1.0,
        'THRESH_LINK_UM' : 0.2, 
        'THRESH_MIN_DURATION' : 40,
        }
    if Dict_TrackMate_Settings is None:
        Dict_TrackMate_Settings = Dict_TrackMate_Settings_DEFAULTS
    else:
        Dict_TrackMate_Settings_DEFAULTS.update(Dict_TrackMate_Settings)
        Dict_TrackMate_Settings = Dict_TrackMate_Settings_DEFAULTS
    print(GREEN + 'Settings: ' + NORMAL, Dict_TrackMate_Settings)
    
    
    # Run TrackMate
    imp = ij.py.to_imageplus(image)
    del(image)
    run_TrackMate(imp, rawTrackPath, PixPerUm, ROI = ROI,
                  **Dict_TrackMate_Settings)
    
    
    # Open the tracks and filters those that are "sticking" to the edges of the ROI
    Tracks = import_TrackMate_tracks(rawTrackPath)
    
    if correct_on_edges_buffer_um > 0:
        buffer_pix = correct_on_edges_buffer_um * PixPerUm
        
        if ROI_MODE == 'Square ROIs':
            Valid_Tracks = []
            for track in Tracks:
                xm = np.median(track[:, 1])
                ym = np.median(track[:, 2])
                dist_x = min(np.abs(xm-0), np.abs(xm-width))
                dist_y = min(np.abs(ym-0), np.abs(ym-height))
                test_x = (dist_x < buffer_pix)
                test_y = (dist_y < buffer_pix)
                if not (test_x or test_y):
                    Valid_Tracks.append(track)
            Tracks = Valid_Tracks
            
        elif ROI_MODE == 'Whole cell':
            Valid_Tracks = []
            Contour_cell = mask_to_contour(Mask_cell)
            Poly_cell = Polygon(shell=Contour_cell)
            Poly_inner_cell = Poly_cell.buffer(-buffer_pix)
            for track in Tracks:
                xm = np.median(track[:, 1])
                ym = np.median(track[:, 2])
                point = MultiPoint([(ym, xm)])
                is_track_in_polygon = Poly_inner_cell.contains(point)
                if is_track_in_polygon:
                    Valid_Tracks.append(track)
            Tracks = Valid_Tracks
        
    # If rectangular ROIs are used, translate tracks coord to be in the referential of the whole image
    if ROI is not None:
        for track in Tracks:
            track[:, 1] += xroi
            track[:, 2] += yroi
            
    # Re-save the cleaned tracks
    export_as_TrackMate_tracks(Tracks, rawTrackPath)
            
    # Plot
    if PLOT:
        if not SHOWPLOT:
            plt.ioff()
        else:
            plt.ion()
            
        setGraphicOptions(mode = 'screen')
        image_raw_0 = load_stack_region(tifPath, time_indices=[0])[0]
        
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle('_'.join(tifName.split('_')[:5]))
        
        ax = axes[0]
        ax.imshow(image_raw_0, cmap='gray')
        if ROI is not None:
            rect = mpl.patches.Rectangle((xroi-0.5, yroi-0.5), width, height,
                                         facecolor='None', edgecolor='r')
            ax.add_patch(rect)
        
        ax = axes[1]
        ax.imshow(image_0, cmap='gray')
        
        ax = axes[2]
        ax.imshow(image_raw_0, cmap='gray')
        if ROI is not None:
            rect = mpl.patches.Rectangle((xroi-0.5, yroi-0.5), width, height,
                                         facecolor='None', edgecolor='r')
            ax.add_patch(rect)
        CL = cL_Set21
        for k in range(len(Tracks)):
            track = Tracks[k]
            color = CL[k%len(CL)]
            ax.plot(track[:,1], track[:,2], ls='-', color=color, lw=0.25)
        
        if SHOWPLOT:
            plt.show()
        
        if SAVEPLOT:
            _, rawTrackName = os.path.split(rawTrackPath)
            figName = rawTrackName.split('.')[0] + '_Plot.png'
            figPath = os.path.join(dstDir, figName)
            fig.savefig(figPath, dpi=500, )
    
    if not SHOWPLOT:
        plt.ion()
    
    # Return tracks    
    return(Tracks)

# %% 2.5 Post-treatment


def is_track_in_polygon(track, poly):
    xm = np.median(track[:, 1])
    ym = np.median(track[:, 2])
    point = MultiPoint([(ym, xm)])
    res = poly.contains(point)
    return(res)


def rawTracks_2_cleanTracks(rawTracks, dstDir, cleanTrackName,
                            Contour_cell, PixPerUm,
                            edge_buffer_cutoff_um = 0, nPoints_cuttoff = 30,
                            column_names = None,
                            RefImg = None, PLOT = False, SHOWPLOT = False, SAVEPLOT = False):
    
    if column_names is None:
        column_names = ['frame', 'x', 'y', 'particle']
    else:
        if len(column_names) != 4:
            raise ValueError("There should be 4 column names and they should be " + \
                   "roughly equivalent to: ['frame', 'x', 'y', 'particle']")
            
    Poly_cell = Polygon(shell=Contour_cell)
    Poly_inner_cell = Poly_cell.buffer(- edge_buffer_cutoff_um * PixPerUm)
    
    all_tracks = []
    for i, track in enumerate(rawTracks):
        nT = len(track)
        
        if is_track_in_polygon(track, Poly_inner_cell) and (nT >= nPoints_cuttoff):
            track = np.concat((track, np.ones((len(track[:,0]), 1), dtype=int) * (i+1)), axis = 1)
            track[:, 0] = track[:, 0].astype(int) + 1
            all_tracks.append(track)
            
    concat_tracks = np.concat(all_tracks, axis = 0)
    df = pd.DataFrame({column_names[k] : concat_tracks[:,k] for k in range(len(column_names))})
    df[column_names[0]] = df[column_names[0]].values.astype(int)
    df[column_names[3]] = df[column_names[3]].values.astype(int)
    df.to_csv(os.path.join(dstDir, cleanTrackName), index=False, sep = '\t')
    
    
    # Plot
    if PLOT:
        if not SHOWPLOT:
            plt.ioff()
        else:
            plt.ion()
            
        setGraphicOptions(mode = 'screen')
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle(cleanTrackName.split('.')[0])
        ColorList = cL_Set21
        
        y_ic, x_ic = Poly_inner_cell.exterior.xy
        Contour_inner_cell = np.array([y_ic, x_ic]).T
        
        ax = axes[0]
        if not (RefImg is None):
            ax.imshow(RefImg, cmap='gray')
        
        
        ax = axes[1]
        if not (RefImg is None):
            ax.imshow(RefImg, cmap='gray')
        for k in range(len(rawTracks)):
            track = rawTracks[k]
            color = ColorList[k%len(ColorList)]
            ax.plot(track[:,1], track[:,2], ls='-', color=color, lw=0.25)
        ax.plot(Contour_cell[:,1], Contour_cell[:,0], ls='-', color='red', lw=1)
        ax.plot(Contour_inner_cell[:,1], Contour_inner_cell[:,0], ls='-', color='cyan', lw=1)
        
        ax = axes[2]
        if not (RefImg is None):
            ax.imshow(RefImg, cmap='gray')
            
        for k in range(len(all_tracks)):
            track = all_tracks[k]
            color = ColorList[k%len(ColorList)]
            ax.plot(track[:,1], track[:,2], ls='-', color=color, lw=0.25)
        
        if SHOWPLOT:
            plt.show()
        
        if SAVEPLOT:
            figName = '_'.join(cleanTrackName.split('_')[:-1]) + '_cleanTracks.png'
            figPath = os.path.join(dstDir, figName)
            fig.savefig(figPath, dpi=500, )
    
    if not SHOWPLOT:
        plt.ion()
    
    return(df)



def correct_drift_in_Tracks(df, fN, tP, dstDir, PixPerUm, FPS, 
                            PLOT = True, SHOWPLOT = False, SAVEPLOT = True, 
                            export_image = False):
    if PLOT:
        i_eg = df['particle'].unique()[50]
        df_eg = df[df['particle']==i_eg]
        x_eg1 = df_eg['x'].to_numpy()
        y_eg1 = df_eg['y'].to_numpy()
        f_eg = df_eg['frame'].to_numpy()
    
    grouped = df.groupby('frame')
    list_df_f = [(f, df_f) for f, df_f in grouped]
    nF = len(list_df_f)
    Dxy = np.zeros((nF, 2))
    for (f1, df_f1), (f2, df_f2) in zip(list_df_f[:-1], list_df_f[1:]):
        df_f_m = pd.merge(df_f1, df_f2, on='particle', how='inner', suffixes=('_1', '_2'))
        df_f_m['dx'] = df_f_m['x_2'] - df_f_m['x_1']
        df_f_m['dy'] = df_f_m['y_2'] - df_f_m['y_1']
        Dxy[f1, 0] = np.mean(df_f_m['dx'].to_numpy()) #/ PixPerUm
        Dxy[f1, 1] = np.mean(df_f_m['dy'].to_numpy()) #/ PixPerUm
    
    sum_Dxy = np.array([[0, 0]] + [np.sum(Dxy[:k, :], axis=0) for k in range(1, nF)])
    
    sDxy = np.zeros_like(Dxy)
    sDxy = savgol_filter(Dxy, 5, 3, axis=0)
    sum_sDxy = np.array([[0, 0]] + [np.sum(sDxy[:k, :], axis=0) for k in range(1, nF)])
    
    Dxy_corr = np.copy(sum_Dxy)
    
    list_df_f = [(f, df_f) for f, df_f in grouped]
    list_results = []
    # list_results = [list_df_f[0][1]]
    for f, df_f in list_df_f: #[1:]:
        df_f['x'] = df_f['x'] - Dxy_corr[f-1, 0]
        df_f['y'] = df_f['y'] - Dxy_corr[f-1, 1]
        list_results.append(df_f)
    df2 = pd.concat(list_results, axis=0)
    df2.sort_values(by=["particle", "frame"], inplace=True)
    # print(df.head())
    # print(df2.head())
    
    if PLOT:
        if not SHOWPLOT:
            plt.ioff()
            
        # fig, axes = plt.subplots(2, 1, figsize=(7, 7), layout='compressed')
        setGraphicOptions(mode='print')
        fig = plt.figure(layout="compressed", figsize=(8, 8))

        gs = mpl.gridspec.GridSpec(3, 3, figure=fig)
        ax1 = fig.add_subplot(gs[0, :])
        ax2 = fig.add_subplot(gs[1, :])
        ax3 = fig.add_subplot(gs[2:, 0])
        ax4 = fig.add_subplot(gs[2:, 1], sharex=ax3, sharey=ax3)
        ax5 = fig.add_subplot(gs[2:, 2], sharex=ax3, sharey=ax3)
        axes = [ax1, ax2, ax3, ax4, ax5]

        axes[0].set_ylabel('dx, dy')
        axes[1].set_ylabel('Smoothed dx, dy')
        ax = axes[0]
        ax.plot(np.arange(0, nF)*FPS, Dxy[:, 0]/PixPerUm, 'b-')
        ax.plot(np.arange(0, nF)*FPS, sum_Dxy[:, 0]/PixPerUm, ls='-', color='cyan')
        ax.plot(np.arange(0, nF)*FPS, Dxy[:, 1]/PixPerUm, 'r-')
        ax.plot(np.arange(0, nF)*FPS, sum_Dxy[:, 1]/PixPerUm, ls='-', color='orange')
        ax.grid()
        ax = axes[1]
        ax.plot(np.arange(0, nF)*FPS, sDxy[:, 0]/PixPerUm, 'b-')
        ax.plot(np.arange(0, nF)*FPS, sum_sDxy[:, 0]/PixPerUm, ls='-', color='cyan')
        ax.plot(np.arange(0, nF)*FPS, sDxy[:, 1]/PixPerUm, 'r-')
        ax.plot(np.arange(0, nF)*FPS, sum_sDxy[:, 1]/PixPerUm, ls='-', color='orange')
        ax.grid()
        ax.set_xlabel('Frame No.')
        
        
        # fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout='compressed',
        #                          sharex=True, sharey=True)
        df2_eg = df2[df2['particle']==i_eg]
        dx_eg, dy_eg = Dxy_corr[f_eg-1, 0], Dxy_corr[f_eg-1, 1]
        x_eg2 = df2_eg['x'].to_numpy()
        y_eg2 = df2_eg['y'].to_numpy()
        ax = axes[2]
        ax.set_aspect('equal', adjustable='box')
        ax.plot(x_eg1-x_eg1[0], y_eg1-y_eg1[0], 'b-')
        ax.grid()
        ax = axes[3]
        ax.set_aspect('equal', adjustable='box')
        ax.plot(dx_eg, dy_eg, 'k-')
        ax.grid()
        ax = axes[4]
        ax.set_aspect('equal', adjustable='box')
        ax.plot(x_eg2-x_eg2[0], y_eg2-y_eg2[0], 'r-')
        ax.grid()

        if SAVEPLOT:
            figName = fN + '_DriftCorr.png'
            figPath = os.path.join(dstDir, figName)
            fig.savefig(figPath)
        if SHOWPLOT:
            plt.show()
        if not SHOWPLOT:
            plt.ion()

    if export_image:
        nT = nF
        img = load_stack_region(tP, time_indices=[i for i in range(nT)])
        tf_img = np.zeros_like(img)
        tf_img[0, :, :] = img[0, :, :]
        # tf_img = []
        # tf_img.append(img[0, :, :])
        for t in range(nT-1): # nF-1
            img_t = img[t+1, :, :]
            tform = skm.transform.EuclideanTransform(translation=(-sum_sDxy[t, 0], -sum_sDxy[t, 1]))
            tf_img[t+1] = skm.transform.warp(img_t, tform.inverse, preserve_range=True)
            # tf_img.append(skm.transform.warp(img_t, tform.inverse, preserve_range=True))
        tf_img = np.array(tf_img)
        fpath = os.path.join(dstDir, fN + '_DriftCorr.tif')
        skm.io.imsave(fpath, tf_img)
        
        
    return(df2, Dxy_corr)


def select_tracks_in_ROIs(df, list_rois, 
                          dstDir, fN, suffix_PyTracksROI):
    grouped = df.groupby('particle')
    List_ROI_dcTrackName = []
    List_dfp_per_ROI = []
    List_ROI_check_functions = []
    List_df_ROI = []
    
    def make_roi_check(x0, y0, x1, y1):
        return lambda x, y: (x0 < x <= x1) and (y0 < y <= y1)
    
    for k, ROI in enumerate(list_rois):
        ROI_dcTrackName = fN + suffix_PyTracksROI + f'_SqROI-0{k+1:.0f}.csv'
        List_ROI_dcTrackName.append(ROI_dcTrackName)
        List_dfp_per_ROI.append([])
        yx0, yx1 = ROI
        y0, x0 = yx0
        y1, x1 = yx1
        ROI_check_function = lambda x, y : ((x0 < x) and (x <= x1)) and ((y0 < y) and (y <= y1))
        List_ROI_check_functions.append(make_roi_check(x0, y0, x1, y1))
    
    for pid, df_p in grouped:
        xmed, ymed = np.median(df_p['x']), np.median(df_p['y'])
        for k, ROI in enumerate(list_rois):
            ROI_check_function = List_ROI_check_functions[k]
            valid = (ROI_check_function(xmed, ymed))
            if valid:
                List_dfp_per_ROI[k].append(df_p)
        
    for k, ROI in enumerate(list_rois):
        df_ROI = pd.concat(List_dfp_per_ROI[k])
        df_ROI.to_csv(os.path.join(dstDir, List_ROI_dcTrackName[k]))
        List_df_ROI.append(df_ROI)
    
    return(List_df_ROI)


# %% 3. Analysis subfunctions



# def compute_MSD(df):
    # df = pd.read_csv(os.path.join(dstDir, cleanTrackName), sep='\t')
    # max_lagtime = int(max_Dt_s * FPS)
    # res_emsd = tp.motion.emsd(df, UmPerPix, FPS, max_lagtime=max_lagtime).reset_index()
    # res_emsd.to_csv(os.path.join(dstDir, msdName), index=False, sep='\t')

#### Pair MSD functions

def tri_to_short_edges(tri, points, thresh_d):
    # Extract all edges from each triangle
    edges = np.vstack([
        tri.simplices[:, [0, 1]],
        tri.simplices[:, [1, 2]],
        tri.simplices[:, [2, 0]]
    ])

    # Sort indices within each edge to make (i, j) and (j, i) identical
    edges = np.sort(edges, axis=1)

    # Remove duplicate edges
    edges = np.unique(edges, axis=0)

    # Convert to a Python list of pairs
    edges = np.array(edges)
    
    pairs = points[edges]
    dists = np.power(np.sum((pairs[:,1,:]-pairs[:,0,:])**2, axis=1), 0.5)
    idx_close_neighbours = (dists < thresh_d)
    edges_close_neighbours = edges[idx_close_neighbours]
    return(edges_close_neighbours, dists)


def get_pairs_for_TRanges_Delaunay(df, PixPerUm, FPS, Nframes,
                                  len_TRanges = 200, delta_TRanges = -1,
                                  dist_th_um = 5):
    df.frame = df.frame.astype(int)
    df.particle = df.particle.astype(int)
    dist_th = dist_th_um * PixPerUm
    
    if delta_TRanges < 0:
        delta_TRanges = len_TRanges
    FI = np.arange(0, Nframes, step=delta_TRanges)
    FF = FI + len_TRanges
    valid = (FF <= Nframes)
    if valid[-1]:
        pass
    else:
        i_stop = findFirst(True, (FF>Nframes))
        FI = FI[:i_stop]
        FF = FF[:i_stop]
    
    dict_TRanges2particles = {f'{fi}_{ff}':{'pid':[], 'xm':[], 'ym':[]} \
                              for fi, ff in zip(FI, FF)}
    list_TRanges = [f'{fi}_{ff}' for fi, ff in zip(FI, FF)]
    list_Pairs = []

    grouped = df.groupby('particle')
    for pid, df_p in grouped:
        frames = df_p['frame'].to_numpy()
        x = df_p['x'].to_numpy()
        y = df_p['y'].to_numpy()

        pfi = frames.min()
        pff = frames.max()

        for fi, ff in zip(FI, FF):
            if pfi <= fi + 1 and ff <= pff:
                mask = (fi <= frames - 1) & (frames - 1 < ff)
                xm = np.median(x[mask])
                ym = np.median(y[mask])

                key = f'{fi}_{ff}'
                result = dict_TRanges2particles[key]
                result['pid'].append(int(pid))
                result['xm'].append(float(xm))
                result['ym'].append(float(ym))
    
    for k, TRange in enumerate(list_TRanges):
        df_parts = pd.DataFrame(dict_TRanges2particles[TRange])
        XY = np.array([df_parts['xm'].values[:],
                       df_parts['ym'].values[:]]).T
        
        tri = Delaunay(XY)
        edges_short, _ = tri_to_short_edges(tri, XY, dist_th)
        close_pairs = df_parts['pid'].values[edges_short]
        
        list_Pairs.append(np.array(close_pairs))    
            
    return(list_TRanges, list_Pairs)




def get_pairs_for_TRanges(df, SCALE, FPS, Nframes,
                          len_TRanges = 200, delta_TRanges = -1,
                          dist_th_um = 5):
    df.frame = df.frame.astype(int)
    df.particle = df.particle.astype(int)
    dist_th = dist_th_um * SCALE
    
    if delta_TRanges < 0:
        delta_TRanges = len_TRanges
    FI = np.arange(0, Nframes, step=delta_TRanges)
    FF = FI + len_TRanges
    valid = (FF <= Nframes)
    if valid[-1]:
        pass
    else:
        i_stop = findFirst(True, (FF>Nframes))
        FI = FI[:i_stop]
        FF = FF[:i_stop]
    
    dict_TRanges2particles = {f'{fi}_{ff}':{'pid':[],'xm':[],'ym':[]} \
                              for fi, ff in zip(FI, FF)}
    dict_TRanges2pairs = {f'{fi}_{ff}':[] for fi, ff in zip(FI, FF)}
    
    PIDs = df.particle.unique()
    for pid in PIDs:
        pfi = np.min(df[df['particle'] == pid]['frame'].values) - 1
        pff = np.max(df[df['particle'] == pid]['frame'].values) - 1
        
        for fi, ff in zip(FI, FF):
            if (pfi <= fi) and (ff-1 <= pff):
                xm = np.median(df[df['particle'] == pid]['x'].values)
                ym = np.median(df[df['particle'] == pid]['y'].values)
                dict_TRanges2particles[f'{fi}_{ff}']['pid'].append(pid)
                dict_TRanges2particles[f'{fi}_{ff}']['xm'].append(xm)
                dict_TRanges2particles[f'{fi}_{ff}']['ym'].append(ym)
    
    for TRange in dict_TRanges2particles.keys():
        df_parts = pd.DataFrame(dict_TRanges2particles[TRange])
        listPairs = []
        while len(df_parts)>1:
            p1 = df_parts['pid'].values[0]
            XY1 = np.array([df_parts['xm'].values[0],
                            df_parts['ym'].values[0]])
            XYothers = np.array([df_parts['xm'].values[1:],
                                 df_parts['ym'].values[1:]]).T
            dists = np.power((np.sum((XYothers - XY1)**2, axis=1)), 0.5)
            min_d = np.min(dists)
            if min_d > dist_th:
                idx_to_drop = df_parts[(df_parts["pid"] == p1)].index
                df_parts.drop(axis=0, index=idx_to_drop, inplace=True)
            else:
                idx_min = np.argmin(dists) + 1
                p2 = df_parts['pid'].values[idx_min]
                listPairs.append((p1, p2))
                idx_to_drop = df_parts[(df_parts["pid"] == p1) | (df_parts["pid"] == p2)].index
                df_parts.drop(axis=0, index=idx_to_drop, inplace=True)
                # except:
                #     print(df_parts)
                
        dict_TRanges2pairs[TRange] = np.array(listPairs)
            
    return(dict_TRanges2pairs)




def get_relative_displacement_by_TRange(df, pairs, TRange):
    FI, FF = map(int, TRange.split('_'))

    # Convert once
    frames = df['frame'].to_numpy(dtype=int)
    particles = df['particle'].to_numpy(dtype=int)
    x = df['x'].to_numpy()
    y = df['y'].to_numpy()

    # Select requested time range
    frame_mask = (frames >= FI + 1) & (frames <= FF)

    frames = frames[frame_mask]
    particles = particles[frame_mask]
    x = x[frame_mask]
    y = y[frame_mask]

    # Keep only particles that occur in pairs
    ids_in_pairs = np.unique(pairs)
    particle_mask = np.isin(particles, ids_in_pairs)

    frames = frames[particle_mask]
    particles = particles[particle_mask]
    x = x[particle_mask]
    y = y[particle_mask]

    # Create a lookup: particle -> (x, y) arrays
    particle_data = {
        pid: (x[particles == pid], y[particles == pid])
        for pid in ids_in_pairs
    }

    N = FF - FI
    T_array = np.arange(1, N + 1)

    list_df_pairs = []

    for pair_id, (id1, id2) in enumerate(pairs):

        x1, y1 = particle_data[id1]
        x2, y2 = particle_data[id2]

        Xpair = x2 - x1
        Ypair = y2 - y1

        list_df_pairs.append(
            pd.DataFrame({
                'pair_id': pair_id,
                'x': Xpair,
                'y': Ypair,
                'frame': T_array
            })
        )
        
    output = pd.concat(list_df_pairs, ignore_index=True)
    return(output)

  
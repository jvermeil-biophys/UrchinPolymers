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
import statsmodels.api as sm
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw
from scipy.spatial import Delaunay
from scipy.signal import savgol_filter

from shapely.geometry import Polygon, MultiPoint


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


def fitLineHuber(X, Y, with_wlm_results = False, with_intercept = True):
    """
    returns: results.params, results \n
    Y=a*X+b ; params[0] = b,  params[1] = a
    
    NB:
        R2 = results.rsquared \n
        ci = results.conf_int(alpha=0.05) \n
        CovM = results.cov_params() \n
        p = results.pvalues \n
    
    This is how one should compute conf_int:
        bse = results.bse \n
        dist = stats.t \n
        alpha = 0.05 \n
        q = dist.ppf(1 - alpha / 2, results.df_resid) \n
        params = results.params \n
        lower = params - q * bse \n
        upper = params + q * bse \n
    """
    if with_intercept:
        X = sm.add_constant(X)
    
    model = sm.RLM(Y, X, M=sm.robust.norms.HuberT())
    results = model.fit()
    params = results.params
    
    if not with_wlm_results:
        out = (results.params, results)
    else:
        weights = results.weights
        w_model = sm.WLS(Y, X, weights)
        w_results = w_model.fit()
        out = (results.params, results, w_results)
    return(out)



def flatten_pandas_index(pandasIndex):
    """
    Flatten a multi-leveled pandas index.

    Parameters
    ----------
    pandasIndex : pandas MultiIndex
        Example: MultiIndex([('course', ''),('A', 'count'),('A', 'sum'),( 'coeff', 'sum')])

    Returns
    -------
    new_pandasIndex : list that can be reasigned as a flatten index.
        In the former example: new_pandasIndex = ['course', 'A_count', 'A_sum', 'coeff_sum']
        
    Example
    -------
    >>> data_agg.columns
    >>> Out: MultiIndex([('course',      ''),
    >>>                 (     'A', 'count'),
    >>>                 (     'A',   'sum'),
    >>>                 ( 'coeff',   'sum')],
    >>>                )
    >>> data_agg.columns = flattenPandasIndex(data_agg.columns)
    >>> data_agg.columns
    >>> Out: Index(['course', 'A_count', 'A_sum', 'coeff_sum'], dtype='object')

    """
    new_pandasIndex = []
    for idx in pandasIndex:
        new_idx = '_'.join(idx)
        while new_idx[-1] == '_':
            new_idx = new_idx[:-1]
        new_pandasIndex.append(new_idx)
    return(new_pandasIndex)



def filter_df(df, Filters):
    GlobalFilter = np.ones_like(Filters[0]).astype(bool)
    for F in Filters:
        GlobalFilter = GlobalFilter & F
    df_f = df[GlobalFilter]
    return df_f


def lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return(colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2]))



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
                            column_names = None, RefImg = None, 
                            PLOT = False, SHOWPLOT = False, SAVEPLOT = False, DIRPLOT = ''):
    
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
            if len(DIRPLOT) > 0:
                figPath = os.path.join(DIRPLOT, figName)
            else:
                figPath = os.path.join(dstDir, figName)
            fig.savefig(figPath, dpi=500, )
    
    if not SHOWPLOT:
        plt.ion()
    
    return(df)



def correct_drift_in_Tracks(df, fN, tP, dstDir, PixPerUm, FPS, 
                            PLOT = True, SHOWPLOT = False, SAVEPLOT = True, DIRPLOT = '',
                            export_image = False, BoundingRect = None):
    if PLOT:
        nt = 0
        ii = 50
        thresh = np.max(df['frame'])//2
        while nt < thresh:
            i_eg = df['particle'].unique()[ii]
            df_eg = df[df['particle']==i_eg]
            nt = len(df_eg)
            ii += 1
        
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
        fig = plt.figure(layout="compressed", figsize=(8, 7))

        gs = mpl.gridspec.GridSpec(2, 3, figure=fig)
        ax1 = fig.add_subplot(gs[0, :])
        # ax2 = fig.add_subplot(gs[1, :])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1], sharex=ax3, sharey=ax3)
        ax5 = fig.add_subplot(gs[1, 2], sharex=ax3, sharey=ax3)
        # axes = [ax1, ax2, ax3, ax4, ax5]
        axes = [ax1, ax3, ax4, ax5]

        axes[0].set_ylabel('dx, dy [µm]')
        # axes[1].set_ylabel('Smoothed dx, dy')
        ax = axes[0]
        TT = np.arange(0, nF)/FPS
        ax.plot(TT, Dxy[:, 0]/PixPerUm, 'b-', label='dx')
        ax.plot(TT, sum_Dxy[:, 0]/PixPerUm, ls='-', 
                color='cyan', label=r'$\Delta X$')
        ax.plot(TT, Dxy[:, 1]/PixPerUm, 'r-', label='dy')
        ax.plot(TT, sum_Dxy[:, 1]/PixPerUm, ls='-', 
                color='orange', label=r'$\Delta Y$')
        ax.grid()
        ax.legend()
        ax.set_xlabel('T (s)')
        # ax = axes[1]
        # ax.plot(np.arange(0, nF)*FPS, sDxy[:, 0]/PixPerUm, 'b-')
        # ax.plot(np.arange(0, nF)*FPS, sum_sDxy[:, 0]/PixPerUm, ls='-', color='cyan')
        # ax.plot(np.arange(0, nF)*FPS, sDxy[:, 1]/PixPerUm, 'r-')
        # ax.plot(np.arange(0, nF)*FPS, sum_sDxy[:, 1]/PixPerUm, ls='-', color='orange')
        # ax.grid()
        # ax.set_xlabel('Frame No.')
        
        
        # fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout='compressed',
        #                          sharex=True, sharey=True)
        df2_eg = df2[df2['particle']==i_eg]
        dx_eg, dy_eg = Dxy_corr[f_eg-1, 0], Dxy_corr[f_eg-1, 1]
        x_eg2 = df2_eg['x'].to_numpy()
        y_eg2 = df2_eg['y'].to_numpy()
        ax = axes[1]
        ax.set_aspect('equal', adjustable='box')
        ax.plot(x_eg1-x_eg1[0], y_eg1-y_eg1[0], 'b-')
        ax.grid()
        ax = axes[2]
        ax.set_aspect('equal', adjustable='box')
        ax.plot(sum_Dxy[:, 0], sum_Dxy[:, 1], ls='-', color='gray', lw=1.0, alpha=0.5)
        ax.plot(dx_eg, dy_eg, 'k-', lw=1.0)
        ax.grid()
        ax.set_title(f'Example on particle n°{i_eg:.0f} [pixel units]')
        ax = axes[3]
        ax.set_aspect('equal', adjustable='box')
        ax.plot(x_eg2-x_eg2[0], y_eg2-y_eg2[0], 'r-')
        ax.grid()

        if SAVEPLOT:
            figName = fN + '_DriftCorr.png'
            if len(DIRPLOT) > 0:
                figPath = os.path.join(DIRPLOT, figName)
            else:
                figPath = os.path.join(dstDir, figName)
            fig.savefig(figPath)
            
        if SHOWPLOT:
            plt.show()
        if not SHOWPLOT:
            plt.ion()

    if export_image:
        if BoundingRect is not None:
            y0, x0 = BoundingRect[0]
            y1, x1 = BoundingRect[1]
            xroi = min(x0, x1)
            yroi = min(y0, y1)
            width = abs(x1 - x0)
            height = abs(y1 - y0)
            x_slice=slice(int(xroi), int(xroi + width))
            y_slice=slice(int(yroi), int(yroi + height))
        else:
            x_slice=None
            y_slice=None
        
        nT = nF
        img = load_stack_region(tP, time_indices=[i for i in range(nT)],
                                x_slice = x_slice, y_slice = y_slice)
        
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


def get_cell_area_from_tracks(df, PixPerUm, 
                              R = None, PLOT = False):
    # R = PixPerUm # Radius of 1 µm
    if R is None:
        R = PixPerUm
    ALPHA = 1/R
    concat_tracks = np.array([df['y'].to_numpy()[::10], df['x'].to_numpy()[::10]]).T
    alpha_shape = alphashape.alphashape(concat_tracks, ALPHA)
    area = alpha_shape.area / (PixPerUm**2)
    if PLOT:
        y_as, x_as = alpha_shape.exterior.xy
        fig, ax = plt.subplots(1, 1)
        ax.set_aspect('equal', adjustable='box')
        ax.plot(x_as, y_as, 'k-', lw=1)
        for pid, df_p in df.groupby('particle'):
            ax.plot(df_p['x'], df_p['y'], 'k-', lw=1)
        plt.show()
    return(area, alpha_shape)
    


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



def make_film_of_pairs_V2(df, PixPerUm, FPS, shape, dirPlots, 
                          plot_frames, dist_th_um = 4):
    plt.ioff()
    setGraphicOptions(mode='print')
    # PixPerUm = cd.PixPerUm_60X_W1
    # FPS = 20
    # plot_frames = np.arange(1, 200, 5)
    # dist_th_um = 4
    nT, nY, nX = shape
    df.frame = df.frame.astype(int)
    df.particle = df.particle.astype(int)
    dist_th = dist_th_um * PixPerUm
    
    # df_f = df[(df['frame']>fi) & (df['frame']<=ff)]
    df_f = df[df['frame'].apply(lambda x : x in plot_frames)]
    
    valid_particles = []
    
    grouped = df_f.groupby('particle')
    for pid, df_p in grouped:
        if len(df_p) == len(plot_frames):
        # if len(df_p) == (ff-fi):
            valid_particles.append(pid)
            
    valid_particles = np.array(valid_particles)
    df_f = df_f[df_f['particle'].apply(lambda x : x in valid_particles)]
    
    grouped = df_f.groupby('particle')
    df_p = grouped.agg({'x':'median', 'y':'median'})
    XY = np.array([df_p['x'].to_numpy(),
                   df_p['y'].to_numpy()]).T
    tri = Delaunay(XY)
    edges_short, _ = tri_to_short_edges(tri, XY, dist_th)
    
    
    grouped = df_f.groupby('frame')
    for f, df_ff in grouped:
        XY = np.array([df_ff['x'].to_numpy(),
                       df_ff['y'].to_numpy()]).T
        
        # tri = Delaunay(XY)
        # edges_short, _ = tri_to_short_edges(tri, XY, dist_th)
        # close_pairs = df_ff['particle'].to_numpy()[edges_short]
        
        fig, axes = plt.subplots(1, 2, figsize = (6, 3), layout='compressed')
    
        ax = axes[0]
        ax.set_xlim([0, nX])
        ax.set_ylim([0, nY])
        ax.triplot(XY[:, 0], XY[:, 1], tri.simplices, 'g-', lw=0.75)
        ax.plot(XY[:, 0], XY[:, 1], ls='', marker='o', ms=1.5)
    
        ax = axes[1]
        ax.set_xlim([0, nX])
        ax.set_ylim([0, nY])
        ax.plot(XY[:, 0], XY[:, 1], ls='', marker='o', ms=1.5, zorder=8)
        for p in edges_short:
            i, j = p
            ax.plot([XY[i, 0], XY[j, 0]], [XY[i, 1], XY[j, 1]], 'g-', lw=0.75, zorder=7)
        
    
        fig.savefig(os.path.join(dirPlots, f'triB_{f:04d}.png'), dpi=200)
        plt.close('all')
        
    plt.ion()
    
    
    
def compute_pairwise_MSD(df, PixPerUm, FPS, Nframes,
                         len_TRanges = 100, delta_TRanges = -1, 
                         dist_th_um = 4, max_Dt_s = 2.5):
    
    list_TRanges, list_Pairs = get_pairs_for_TRanges_Delaunay(
        df, PixPerUm, FPS, Nframes,
        len_TRanges = len_TRanges, 
        delta_TRanges = delta_TRanges,
        dist_th_um = dist_th_um
        )
    
    pairMSD = []
    max_lagtime = int(max_Dt_s * FPS)
    
    for k, TRange in enumerate(list_TRanges):
        pairs = list_Pairs[k]
        df_pairs = get_relative_displacement_by_TRange(df, pairs, TRange)
        res_pair_emsd = tp.motion.emsd(df_pairs.rename(columns={'pair_id':'particle'}), 
                                       1/PixPerUm, FPS, max_lagtime=max_lagtime).reset_index()
        pairMSD.append(res_pair_emsd)

    df_allTRange_pair_MSD = pd.concat([pairMSD[0]['lagt']] + [df['msd'] for df in pairMSD], axis=1)
    df_allTRange_pair_MSD.columns = ['lagt'] + [f'msd_{tr}' for tr in list_TRanges]
    mean_msd = np.mean(df_allTRange_pair_MSD.loc[:, [f'msd_{tr}' for tr in list_TRanges]].to_numpy(), 
                       axis = 1)

    df_allTRange_pair_MSD['msd_mean'] = mean_msd
    
    return(df_allTRange_pair_MSD)
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 23 16:50:16 2021
@authors: Joseph Vermeil

Main_AutoTrackmate.py - DESCRIPTION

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

# %% Imports & General Settings

#### Imports

import os
import sys
import time

import numpy as np
import pandas as pd
import trackpy as tp
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

import Toolbox_AutoTrackmate_Jiawei as tbT
import Toolbox_TrackAnalysis_Jiawei as tbA

#### Settings

# Path_IntraCellTracking = "C:\\Users\\Utilisateur\\Desktop\\IntraCellTracking\\"
# Path_IntraCellTracking = "F:\\IntraCellTracking\\"
Path_IntraCellTracking = ".//Test_Dataset"


# %% Function for the all-in-one pipeline




# %% Day of expt

# %%% Paths & Setting


# %%% Get ROIs

# %%% Run Trackmate

# %% ---



# %% EXAMPLE V2
# These can be ran on the test dataset

# %%% New helper functions

def find_files(mainDir, list_strictTarget_strings, list_target_strings, list_excluded_strings):
    """
    Recursively search mainDir and return the paths of all files (not directories)
    whose full path contains ALL strings of list_target_strings 
    and NONE of list_excluded_strings.
 
    The check is case-sensitive and applies to the full path
    (folders + file name), not to the content of the files.
    """
    list_file_paths = []
 
    for root, dirs, files in os.walk(mainDir):
        for name in files:
            file_path = os.path.join(root, name)
            # print(file_path)
            crit1 = all(s in file_path for s in list_strictTarget_strings)
            crit2 = any(s in file_path for s in list_target_strings) or (len(list_target_strings)==0)
            crit3 = not any(s in file_path for s in list_excluded_strings)
            if crit1 and crit2 and crit3:
                list_file_paths.append(file_path)
 
    return list_file_paths

def get_source_tifs_path(mainDir, lsts=[], lts=[], les=[]):
    DEFAULT_lsts = ['.ome', 'yolk']
    lsts = DEFAULT_lsts + lsts
    list_file_paths = find_files(mainDir, lsts, lts, les)
    return list_file_paths

def get_TrackMate_tracks_path(mainDir, lsts=[], lts=[], les=[]):
    DEFAULT_lsts = ['_TmTracks.xml']
    lsts = DEFAULT_lsts + lsts
    list_file_paths = find_files(mainDir, lsts, lts, les)
    return list_file_paths

def get_DriftCorrected_tracks_path(mainDir, lsts=[], lts=[], les=[]):
    DEFAULT_lsts = ['_PyTracks_DC.csv']
    lsts = DEFAULT_lsts + lsts
    list_file_paths = find_files(mainDir, lsts, lts, les)
    return list_file_paths

def get_MSD_files_path(mainDir, lsts=[], lts=[], les=[]):
    DEFAULT_lsts = ['_MSD.csv']
    lsts = DEFAULT_lsts + lsts
    list_file_paths = find_files(mainDir, lsts, lts, les)
    return list_file_paths

def get_pMSD_files_path(mainDir, lsts=[], lts=[], les=[]):
    DEFAULT_lsts = ['_pMSD.csv']
    lsts = DEFAULT_lsts + lsts
    list_file_paths = find_files(mainDir, lsts, lts, les)
    return list_file_paths

def get_roi_number_in_file_name(fileName):
    l = fileName.split('_')
    for s in l[::-1]:
        if 'roi' in s:
            return int(s.split('-')[-1])
    return None

def fit_Nd_msd(T_axis, MSD_values, iLow, iHigh, 
               Nd=2, fits_list = ['lin', 'full', 'lowDt', 'highDt', 'lin_highDt']):
    """
    Fit the standard set of MSD metrics on a d-D MSD curve.
    (MSD_1D = 2·D·Δt | MSD_2D = 4·D·Δt).
    Returns a dict of fit results.
    """
    res = {}
    valid = np.isfinite(MSD_values) & (MSD_values > 0)
    res_keys = []
    if 'lin' in fits_list:
        res_keys += ['D_lin']
    if 'full' in fits_list:
        res_keys += ['k_full', 'D_full',]
    if 'lowDt' in fits_list:
        res_keys += ['k_lowDt', 'D_lowDt',]
    if 'highDt' in fits_list:
        res_keys += ['k_highDt', 'D_highDt']
    if 'lin_highDt' in fits_list:
        res_keys += ['D_lin_highDt']
    if ('highDt' in fits_list) and ('lowDt' in fits_list):
        res_keys += ['tc']
    
    if valid.sum() < 6:
        for key in res_keys:
            res[key] = np.nan
        return res

    T   = T_axis[valid]
    MSD = MSD_values[valid]
    k_dim = int(2*Nd)

    # Linear fit – full range
    if 'lin' in fits_list:
        try:
            parms, _ = tbA.fitLineHuber(T, MSD, with_intercept=False)
            res['D_lin'] = parms[0] / k_dim
        except Exception:
            res['D_lin'] = np.nan

    # Log-log fit – full range
    if 'full' in fits_list:
        try:
            parms, _ = tbA.fitLineHuber(np.log(T), np.log(MSD), with_intercept=True)
            b, a = parms
            res['k_full'] = a
            res['D_full'] = np.exp(b) / k_dim
        except Exception:
            res['k_full'] = res['D_full'] = np.nan

    # Log-log fit – low-Δt range
    if 'lowDt' in fits_list:
        valid_low = np.isfinite(MSD_values[:iLow]) & (MSD_values[:iLow] > 0)
        T_low, MSD_low = T_axis[:iLow][valid_low], MSD_values[:iLow][valid_low]
        if len(T_low) >= 3:
            try:
                # parms, _ = ufun.fitLineHuber(np.log(T_low), np.log(MSD_low), with_intercept=True)
                # b, a = parms
                parms = np.polyfit(np.log(T_low), np.log(MSD_low), 1)
                a, b = parms
                res['k_lowDt'] = a
                res['D_lowDt'] = np.exp(b) / k_dim
            except Exception:
                res['k_lowDt'] = res['D_lowDt'] = np.nan
        else:
            res['k_lowDt'] = res['D_lowDt'] = np.nan

    # Linear + log-log fits – high-Δt range
    if 'highDt' in fits_list:
        valid_high = np.isfinite(MSD_values[iHigh:]) & (MSD_values[iHigh:] > 0)
        T_high, MSD_high = T_axis[iHigh:][valid_high], MSD_values[iHigh:][valid_high]
        if len(T_high) >= 6:
            try:
                parms, _ = tbA.fitLineHuber(T_high, MSD_high, with_intercept=False)
                res['D_lin_highDt'] = parms[0] / k_dim
            except Exception:
                res['D_lin_highDt'] = np.nan
            try:
                # parms, _ = ufun.fitLineHuber(np.log(T_high), np.log(MSD_high), with_intercept=True)
                # b, a = parms
                parms = np.polyfit(np.log(T_high), np.log(MSD_high), 1)
                a, b = parms
                res['k_highDt'] = a
                res['D_highDt'] = np.exp(b) / k_dim
            except Exception:
                res['k_highDt'] = res['D_highDt'] = np.nan
        else:
            res['D_lin_highDt'] = res['k_highDt'] = res['D_highDt'] = np.nan

    # Cross-over time
    if ('highDt' in fits_list) and ('lowDt' in fits_list):
        try:
            res['tc'] = (res['D_lowDt'] / res['D_highDt']) ** \
                        (1 / (res['k_highDt'] - res['k_lowDt']))
        except Exception:
            res['tc'] = np.nan

    return(res)

# %%% Settings & Paths

#### Image properties
UmPerPix = tbA.UmPerPix_60X_W1
PixPerUm = 1/UmPerPix
FPS = 10


#### File suffix
# suffix_squareROI = '_listSquareROIs.json'
suffix_contour =  '_contour.txt'
# suffix_mask = '_cellMask.npy'
suffix_TmTracks = '_TmTracks.xml'
suffix_PyTracks = '_PyTracks.csv'
suffix_DriftCorr = '_XYdrift.txt'
suffix_PyTracks_DriftCorr = '_PyTracks_DC.csv'
suffix_Msd = '_MSD.csv'
suffix_pMsd = '_pMSD.csv'

#### Paths
# Path_IntraCellTracking = os.path.join(r'C:\Users', r'josep\Desktop\Seafile\IntraCellTracking\Jiawei_Yolk')
Path_IntraCellTracking = os.path.join(r'F:\IntraCellTracking', 'Jiawei_Yolk')
# Path_IntraCellTracking = os.path.join(r'C:\Users', 'Joseph', 'Desktop', 'IntraCellTracking', 'Jiawei_Yolk')



# %%% Step-by-step pipeline
   

# %%%% 1. Run Trackmate

# %%%%% Parameters for TrackMate
Dict_TrackMate_Settings = {
    'RADIUS_UM' : 0.8, 
    'THRESH_SPOT_QLT' : 0.25,
    'THRESH_LINK_UM' : 0.25, 
    'THRESH_MIN_DURATION' : 30,
    }

# %%%%% Paths for TrackMate


mainDir = os.path.join(Path_IntraCellTracking, 'Example - Copie')
test = os.path.isdir(mainDir)
if not test:
    print(tbA.RED + f'Error: {mainDir} does not exist' + tbA.NORMAL)

list_strictTarget_strings = ['60wx_20fps_yolk_8cell_6']
list_target_strings = []
list_excluded_strings = []
tifPaths = get_source_tifs_path(mainDir, 
                                lsts=list_strictTarget_strings,
                                lts=list_target_strings, 
                                les=list_excluded_strings)
tifNames = [os.path.split(tP)[1] for tP in tifPaths]
fileNames = [fN.split('.')[0] for fN in tifNames]

for tP in tifPaths:
    test = os.path.isfile(tP)
    if not test:
        print(tbA.RED + f'Error: {tP} does not exist' + tbA.NORMAL)
        
print(tifNames)

# %%%%% Run TrackMate

print(tbA.BRIGHTORANGE + '\n\n2. Running Trackmate' + tbA.NORMAL)
for i in range(len(fileNames)):
    tP, fN = tifPaths[i], fileNames[i]
    
    top = time.time()
    print(tbA.CYAN + f'\nFile {i+1:.0f}/{len(fileNames):.0f} - {fN}...' + tbA.NORMAL)
    
    tifDir, _ = os.path.split(tP)
    dstDir = tifDir
    plotDir = os.path.join(tifDir, 'plots')
    if not os.path.exists(plotDir):
        os.mkdir(plotDir)
    listFiles = os.listdir(tifDir)
    listContourFiles = [f for f in listFiles if \
                            ((suffix_contour in f) and (fN in f))]
    if len(listContourFiles) == 0:
        print(tbA.RED + f'Error: No hand-drawn contours found for {fN}' + tbA.NORMAL)
        continue
    
    for cf in listContourFiles:
        idx_contour = get_roi_number_in_file_name(cf)
        print(tbA.BLUE + f'\nTracking within contour {idx_contour:.0f}/{len(listContourFiles):.0f}...' + tbA.NORMAL)
        df_c = pd.read_csv(os.path.join(tifDir, cf), sep='\t', names=['x', 'y'])
        x0, x1 = np.min(df_c.x), np.max(df_c.x)
        y0, y1 = np.min(df_c.y), np.max(df_c.y)
        BoundingRect = [[y0, x0], [y1, x1]]
        HandContour = np.array([df_c.y.to_numpy(), df_c.x.to_numpy()]).T
        
        rawTrackName = fN + f'_roi-{idx_contour:.0f}' + suffix_TmTracks
        
        tbT.pretreat_and_track_NbYolk(
            tP, rawTrackName, dstDir, PixPerUm, 
            Dict_TrackMate_Settings = Dict_TrackMate_Settings,
            time_indices = None, BoundingRect = BoundingRect, 
            Contour = HandContour, buffer_um = 0.5,
            PLOT = True, SHOWPLOT = False, 
            SAVEPLOT = True, DIRPLOT = plotDir)

    print(tbA.GREEN + f'\nDone in {time.time()-top:.3f} s' + tbA.NORMAL)
    

# %%%% 2. From Tracks in Trackmate format to Python format 
# -> Use it to compute drift
# -> Select the tracks from ROI if necessary

# %%%%% Parameters

EXPORT_DRIFT_CORRECTED_IMAGE = False

# %%%%% Paths of raw tracks

mainDir = os.path.join(Path_IntraCellTracking, 'Example - Copie')
test = os.path.isdir(mainDir)
if not test:
    print(tbA.RED + f'Error: {mainDir} does not exist' + tbA.NORMAL)

df_results_file = 'Data_results.csv'
df_results_path = os.path.join(mainDir, df_results_file)

FPS = 1/0.4

list_strictTarget_strings = ['60wx_20fps_yolk_8cell_6AVG_']
list_target_strings = []
list_excluded_strings = []

TmTracksPaths = get_TrackMate_tracks_path(mainDir, 
                                          lsts=list_strictTarget_strings,
                                          lts=list_target_strings, 
                                          les=list_excluded_strings)
TmTracksNames = [os.path.split(tP)[1] for tP in TmTracksPaths]
roiFileNames = ['_'.join(fN.split('_')[:-1]) for fN in TmTracksNames]

for ttP in TmTracksPaths:
    test = os.path.isfile(ttP)
    if not test:
        print(tbA.RED + f'Error: {ttP} does not exist' + tbA.NORMAL)
        
print(TmTracksNames)


# %%%%% Run the analysis

tracks_rows = {}

print(tbA.BRIGHTORANGE + '\n\n2. Tracks formatting step\n' + tbA.NORMAL)
for i in range(len(TmTracksPaths)): #len(fileNames)
    # Set paths
    ttP, ttN, roifN = TmTracksPaths[i], TmTracksNames[i], roiFileNames[i]
    rootfN = '_'.join(roifN.split('_')[:-1])
    dirPath, _ = os.path.split(ttP)
    
    tP = get_source_tifs_path(dirPath, lts=['_'.join(roifN.split('_')[:-1])], les=[])[0]
    _, tN = os.path.split(tP)
    
    cf = roifN + suffix_contour
    idx_contour = get_roi_number_in_file_name(cf)
    
    dstDir = dirPath
    plotDir = os.path.join(dstDir, 'plots')
    if not os.path.exists(plotDir):
        os.mkdir(plotDir)
    PyTracksName = roifN + suffix_PyTracks
    
    print(tbA.CYAN + f'File {i+1:.0f}/{len(TmTracksPaths):.0f} - {roifN}...' + tbA.NORMAL)
    top = time.time()
    
    
    df_c = pd.read_csv(os.path.join(dirPath, cf), sep='\t', names=['x', 'y'])
    x0, x1 = np.min(df_c.x), np.max(df_c.x)
    y0, y1 = np.min(df_c.y), np.max(df_c.y)
    BoundingRect = [[y0, x0], [y1, x1]]
    HandContour = np.array([df_c.y.to_numpy(), df_c.x.to_numpy()]).T
    
    TmTracks = tbA.import_TrackMate_tracks(os.path.join(dirPath, ttN))
    
    print(tbA.ORANGE + '--> i. Making clean tracks' + tbA.NORMAL)
    # img_0 = tbA.load_stack_region(tP, time_indices=[0])[0]
    df = tbA.rawTracks_2_cleanTracks(
        TmTracks, dstDir, PyTracksName,
        HandContour, PixPerUm,
        edge_buffer_cutoff_um = 0, nPoints_cuttoff = 30,
        # RefImg = img_0, 
        # PLOT = False, SHOWPLOT = False, SAVEPLOT = False, DIRPLOT = plotDir,
        )
    
    print(tbA.ORANGE + '--> ii. Correcting Drift' + tbA.NORMAL)
    df2, Dxy_corr = tbA.correct_drift_in_Tracks(
        df, roifN, tP, dstDir, PixPerUm, FPS, 
        PLOT = True, SHOWPLOT = False, SAVEPLOT = True, DIRPLOT = plotDir, 
        export_image = EXPORT_DRIFT_CORRECTED_IMAGE, 
        BoundingRect = BoundingRect,
        )
    
    driftArrayName = roifN + suffix_DriftCorr
    np.savetxt(os.path.join(dstDir, driftArrayName), Dxy_corr)
    
    dcTrackName = roifN + suffix_PyTracks_DriftCorr
    df2.to_csv(os.path.join(dstDir, dcTrackName), sep='\t')
    
    # Analyse the tracks
    print(tbA.ORANGE + '--> iii. Prepare results table' + tbA.NORMAL)
    N_roi = np.sum(np.array([rootfN in roifN for roifN in roiFileNames]))
    N_tracks = len(df['particle'].unique())
    # R = PixPerUm
    area, alpha_shape = tbA.get_cell_area_from_tracks(df, PixPerUm, 
                                                      R = 4*PixPerUm, PLOT = False)
    row = {'N_roi':int(N_roi), 'N_frames':int(np.max(df['frame'])), 
           'N_tracks':int(N_tracks), 'area':int(area)}
    tracks_rows[roifN] = row
    
    print(tbA.GREEN + f'Done in {time.time()-top:.3f} s' + tbA.NORMAL)
    # print('\n')


# Make / Edit the results table
print(tbA.CYAN + 'Edit / create the results table...' + tbA.NORMAL)
if os.path.isfile(df_results_path):
    df_results = pd.read_csv(df_results_path)
    existing_rows = df_results['roi_name'].to_numpy()
    for roifN in roiFileNames:
        rootfN = '_'.join(roifN.split('_')[:-1])
        roi_num = get_roi_number_in_file_name(roifN)
        if not (roifN in existing_rows):
            i_row = len(df_results)
            df_results.loc[i_row, 'roi_name'] = roifN
            df_results.loc[i_row, 'root_name'] = rootfN
            df_results.loc[i_row, 'roi_num'] = int(roi_num)
    
else:
    df_results = pd.DataFrame({})
    for roifN in roiFileNames:
        rootfN = '_'.join(roifN.split('_')[:-1])
        roi_num = get_roi_number_in_file_name(roifN)
        i_row = len(df_results)
        df_results.loc[i_row, 'roi_name'] = roifN
        df_results.loc[i_row, 'root_name'] = rootfN
        df_results.loc[i_row, 'roi_num'] = int(roi_num)
    
for roifN in roiFileNames:
    row = tracks_rows[roifN]
    i_row = df_results[df_results['roi_name'] == roifN].index
    for k, v in row.items():
        df_results.loc[i_row, k] = v
    
df_results.to_csv(df_results_path, index=False)
print(tbA.DARKGREEN + f'Done ! Table save at:\n{df_results_path}' + tbA.NORMAL)


# %%%% 3. From Tracks in Python format to MSD and pairMSD

# %%%%% Parameters

max_Dt_s = 5
lowDt_upper = 0.5
highDt_lower = 1.0

pMSD_max_Dt_s = 5
pMSD_TRange_Dt_s = 10
pMSD_delta_TRanges = -1
pMSD_dist_th_um = 4 



# %%%%% Paths

mainDir = os.path.join(Path_IntraCellTracking, 'Example - Copie')
test = os.path.isdir(mainDir)
if not test:
    print(tbA.RED + f'Error: {mainDir} does not exist' + tbA.NORMAL)
    
df_results_file = 'Data_results.csv'
df_results_path = os.path.join(mainDir, df_results_file)

FPS = 1/0.4

list_strictTarget_strings = ['60wx_20fps_yolk_8cell_6AVG_']
list_target_strings = [] # ['8cell', 'blastulal']
list_excluded_strings = []

PyTracksPaths = get_DriftCorrected_tracks_path(mainDir, 
                                               lsts=list_strictTarget_strings,
                                               lts=list_target_strings, 
                                               les=list_excluded_strings)
# print(PyTracksPaths)
PyTracksNames = [os.path.split(tP)[1] for tP in PyTracksPaths]
roiFileNames = ['_'.join(fN.split('_')[:-2]) for fN in PyTracksNames]

for ptP in PyTracksPaths:
    test = os.path.isfile(ptP)
    if not test:
        print(tbA.RED + f'Error: {ptP} does not exist' + tbA.NORMAL)
        
print(PyTracksNames)


# %%%%% Run MSD analysis

# (tifNames, dstDir, res_file_path,
# PixPerUm, FPS, 
# max_Dt_s, lowDt_upper, highDt_lower,
# Do_MSD = True, Do_PairMSD = False):
    
# fileNames = [fN.split('.')[0] for fN in tifNames]
# tifPaths = [os.path.join(srcDir, tifName) for tifName in tifNames]

fits_rows = {}
fits_rows_pairs = {}
fits_list = ['lin', 'highDt', 'lin_highDt'] # ['lin', 'full', 'lowDt', 'highDt', 'lin_highDt']

for i in range(len(PyTracksPaths)):
    # Set paths
    ptP, ptN, fN = PyTracksPaths[i], PyTracksNames[i], roiFileNames[i]
    dirPath, _ = os.path.split(ptP)
    
    tP = get_source_tifs_path(dirPath, lts=['_'.join(fN.split('_')[:-1])], les=[])[0]
    _, tN = os.path.split(tP)
    
    cf = fN + suffix_contour
    idx_contour = get_roi_number_in_file_name(cf)
    
    dstDir = dirPath
    plotDir = os.path.join(dstDir, 'plots')
    if not os.path.exists(plotDir):
        os.mkdir(plotDir)
        
    msdName = fN + suffix_Msd
    pmsdName = fN + suffix_pMsd
    
    print(tbA.CYAN + f'\nFile {i+1:.0f}/{len(PyTracksPaths):.0f} - {fN}' + tbA.NORMAL)

    #### Import tracks, run trackpy.emsd, fit MSD
    print(tbA.BRIGHTORANGE + '4. MSD compute & fit step' + tbA.NORMAL)
    
    df = pd.read_csv(ptP, sep='\t')
    
    # MSD
    print(tbA.ORANGE + '--> i. Computing MSD...' + tbA.NORMAL, end='')
    top = time.time()
    max_lagtime = int(max_Dt_s * FPS)
    res_emsd = tp.motion.emsd(df, 1/PixPerUm, FPS, max_lagtime=max_lagtime).reset_index()
    res_emsd.to_csv(os.path.join(dstDir, msdName), index=False)

    T, MSD = res_emsd['lagt'].values, res_emsd['msd'].values
    iLow = tbA.findFirst(lowDt_upper, T) + 1
    iHigh = tbA.findFirst(highDt_lower, T)
    res_MSDfit = fit_Nd_msd(T, MSD, iLow, iHigh, Nd=2, fits_list=fits_list)
    fits_rows[fN] = res_MSDfit
    print(tbA.GREEN + f' Done in {time.time()-top:.3f} s' + tbA.NORMAL)
    
    # pMSD
    print(tbA.ORANGE + '--> ii. Computing pair-wise MSD...' + tbA.NORMAL, end='')
    top = time.time()
    pMSD_len_TRanges = int(pMSD_TRange_Dt_s * FPS)
    # pMSD_max_lagtime = int(pMSD_max_Dt_s * FPS)

    N_frames = int(np.max(df['frame']))
    res_pmsd = tbA.compute_pairwise_MSD(
        df, PixPerUm, FPS, N_frames,
        len_TRanges = pMSD_len_TRanges, 
        delta_TRanges = pMSD_delta_TRanges, 
        dist_th_um = pMSD_dist_th_um, 
        max_Dt_s = pMSD_max_Dt_s,
        )
    res_pmsd.to_csv(os.path.join(dstDir, pmsdName), index=False)
    
    T, pMSD = res_pmsd['lagt'].values, res_pmsd['msd_mean'].values
    iLow = tbA.findFirst(lowDt_upper, T) + 1
    iHigh = tbA.findFirst(highDt_lower, T)
    res_pMSDfit = fit_Nd_msd(T, pMSD/2, iLow, iHigh, Nd=2, fits_list=fits_list)
    fits_rows_pairs[fN] = res_pMSDfit
    print(tbA.GREEN + f' Done in {time.time()-top:.3f} s' + tbA.NORMAL)


# Make / Edit the results table
print(tbA.CYAN + 'Edit / create the results table...' + tbA.NORMAL)
if os.path.isfile(df_results_path):
    df_results = pd.read_csv(df_results_path)
    existing_rows = df_results['roi_name'].to_numpy()
    for roifN in roiFileNames:
        fN = '_'.join(roifN.split('_')[:-1])
        roi_num = get_roi_number_in_file_name(roifN)
        if not roifN in existing_rows:
            i_row = len(df_results)
            df_results.loc[i_row, 'roi_name'] = roifN
            df_results.loc[i_row, 'root_name'] = fN
            df_results.loc[i_row, 'roi_num'] = int(roi_num)
    
else:
    df_results = pd.DataFrame({})
    for roifN in roiFileNames:
        fN = '_'.join(roifN.split('_')[:-1])
        roi_num = get_roi_number_in_file_name(roifN)
        i_row = len(df_results)
        df_results.loc[i_row, 'roi_name'] = roifN
        df_results.loc[i_row, 'root_name'] = fN
        df_results.loc[i_row, 'roi_num'] = int(roi_num)
    
for roifN in roiFileNames:
    row = fits_rows[roifN]
    i_row = df_results[df_results['roi_name'] == roifN].index
    for k, v in row.items():
        df_results.loc[i_row, k] = v
        
    row = fits_rows_pairs[roifN]
    i_row = df_results[df_results['roi_name'] == roifN].index
    for k, v in row.items():
        df_results.loc[i_row, 'pair_' + k] = v
    
df_results.to_csv(df_results_path, index=False)
print(tbA.GREEN + f'Done ! Table save at:\n{df_results_path}' + tbA.NORMAL)


# %%%% 4. Plots

# %%%%% 1. Make the merged dataset

mainDir = os.path.join(Path_IntraCellTracking, 'Example - Copie')
if not os.path.isdir(mainDir):
    print(tbA.RED + f'Error: {mainDir} does not exist' + tbA.NORMAL)
    
filmDir = os.path.join(mainDir, 'Films')
plotDir = os.path.join(mainDir, 'Plots')
if not os.path.exists(plotDir):
    os.mkdir(plotDir)

df_films_file = 'Data_films.csv'
df_films_path = os.path.join(mainDir, df_films_file)
if not os.path.isfile(df_films_path):
    print(tbA.RED + f'Error: {df_films_path} does not exist' + tbA.NORMAL)
    
df_results_file = 'Data_results.csv'
df_results_path = os.path.join(mainDir, df_results_file)
if not os.path.isfile(df_results_path):
    print(tbA.RED + f'Error: {df_results_path} does not exist' + tbA.NORMAL)

df_films = pd.read_csv(df_films_path)
df_results = pd.read_csv(df_results_path)

df_films['root_name'] = df_films['image_file'].apply(lambda x : x.split('.')[0])
df = pd.merge(df_films, df_results, on='root_name', how='right', suffixes=('', '_2'))


dict_rename = {
    '1cell':'1 cell', '8cells':'8 cells', 'blastula':'Blastula',
    'D_lin_highDt': r'$D_{lin}$ [µm²/s]',
    'k_highDt': r'$\alpha_{\Delta t > 1s}$',
    'pair_D_lin_highDt': r'pair - $D_{lin}$ [µm²/s]',
    'pair_k_highDt': r'pair - $\alpha_{\Delta t > 1s}$',
    }




# %%%%% 2. Make summary plots

df_f = df[df['root_name'].apply(lambda x : '60wx_20fps_yolk_8cell_6' in x)]

stage_order = ['1cell', '8cells', 'blastula']
stage_names = [dict_rename[s] for s in stage_order]
cL = tbA.cL_Set21
stage_color = {stage_order[i]:cL[i] for i in range(len(stage_order))}

list_roifN = df_f['roi_name'].unique().to_numpy()


for i in range(len(list_roifN)): # len(list_roifN)
    roi_fN = list_roifN[i]
    print(roi_fN)
    idx = df_f[df_f['roi_name'] == roi_fN].index[0]
    stage = df_f.loc[idx, 'stage']
    color = stage_color[stage]
    
    tifDir = df_f.loc[idx, 'folder']
    tifName = df_f.loc[idx, 'image_file']
    contourName = roi_fN + suffix_contour
    
    
    
    imshape, imtype = tbA.tiff_inspect(os.path.join(filmDir, tifDir, tifName))
    nT, nY, nX = imshape
    
    df_contour = pd.read_csv(os.path.join(filmDir, tifDir, contourName), sep='\t', names=['x', 'y'])
    x0, x1 = np.min(df_contour.x), np.max(df_contour.x)
    y0, y1 = np.min(df_contour.y), np.max(df_contour.y)
    xroi = min(x0, x1)
    yroi = min(y0, y1)
    width = abs(x1 - x0)
    height = abs(y1 - y0)
    x_slice=slice(int(xroi), int(xroi + width))
    y_slice=slice(int(yroi), int(yroi + height))
    
    Im = tbA.load_stack_region(os.path.join(filmDir, tifDir, tifName), 
                               time_indices=[nT//2], 
                               x_slice=None, y_slice=None)[0]
    
    Im_roi = tbA.load_stack_region(os.path.join(filmDir, tifDir, tifName), 
                                   time_indices=[nT//2], 
                                   x_slice=x_slice, y_slice=y_slice)[0]
    
    df_DC = pd.read_csv(os.path.join(filmDir, tifDir, roi_fN + suffix_PyTracks_DriftCorr),
                        sep='\t')
    df_MSD = pd.read_csv(os.path.join(filmDir, tifDir, roi_fN + suffix_Msd))
    df_pMSD = pd.read_csv(os.path.join(filmDir, tifDir, roi_fN + suffix_pMsd))
    
    
    tbA.setGraphicOptions(mode='print')
    # fig, axes = plt.subplots(3, 2, figsize=(8, 12), layout='compressed')
    # axes_f = axes.flatten('C')
    
    fig = plt.figure(figsize=(8, 8), layout='compressed')
    fig.suptitle(roi_fN)
    
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4, sharex=ax3, sharey=ax3)
    # ax5 = fig.add_subplot(3, 2, 5)
    # ax6 = fig.add_subplot(3, 2, 6)
    axes_f = [ax1, ax2, ax3, ax4] #, ax5, ax6]
    
    ax = axes_f[0]
    ax.imshow(Im, cmap='gray')
    rect = mpl.patches.Rectangle((xroi-0.5, yroi-0.5), width, height,
                                 facecolor='None', edgecolor='r')
    ax.add_patch(rect)
    
    ax = axes_f[1]
    ax.imshow(Im_roi, cmap='gray')
    cL = tbA.cL_Set21
    grouped = df_DC.groupby('particle')
    for pid, df_p in grouped:
        track = np.array([df_p['x'].to_numpy() - x0, 
                          df_p['y'].to_numpy() - y0]).T
        c = cL[pid%len(cL)]
        ax.plot(track[:,0], track[:,1], ls='-', color=c, lw=0.25)
        
    ax = axes_f[2]
    ax.set_xscale('log')
    ax.set_yscale('log')
    T, MSD = df_MSD['lagt'].to_numpy(), df_MSD['msd'].to_numpy()
    D, alpha = df_f.loc[idx, 'D_highDt'], df_f.loc[idx, 'k_highDt']
    MSD_fit = 4*D * T**alpha
    text_fit = r'Fit $\Delta t > 1s$' + f'\nD={D:.1e}' + r' [$\mu m/s^{-\alpha}$]' + \
        '\n' + r'$\alpha$' + f'={alpha:.2f}'
    ax.plot(T, MSD, ls='-', c=color, lw=1.5, label='Msd')
    ax.plot(T, MSD_fit, ls='--', c=tbA.lighten_color(color, 1.5), 
            lw=1.0, label=text_fit)
    ax.set_xlabel('lag time (s)')
    ax.set_ylabel('MSD (µm²)')
    ax.legend(fontsize=7)
    ax.grid()
    
    ax = axes_f[3]
    ax.set_xscale('log')
    ax.set_yscale('log')
    T, MSD = df_pMSD['lagt'].to_numpy(), df_pMSD['msd_mean'].to_numpy()
    D, alpha = df_f.loc[idx, 'pair_D_highDt'], df_f.loc[idx, 'pair_k_highDt']
    MSD_fit = 4*D * T**alpha
    text_fit = r'Fit $\Delta t > 1s$' + f'\nD={D:.1e}' + r' [$\mu m/s^{-\alpha}$]' + \
        '\n' + r'$\alpha$' + f'={alpha:.2f}'
    ax.plot(T, MSD/2, ls='-', c=color, lw=1.5, label='pair-Msd / 2')
    ax.plot(T, MSD_fit, ls='--', c=tbA.lighten_color(color, 1.5), 
            lw=1.0, label=text_fit)
    ax.set_xlabel('lag time (s)')
    ax.set_ylabel('pair-MSD (µm²)')
    ax.legend(fontsize=7)
    ax.grid()

    fig.savefig(os.path.join(plotDir, f'{roi_fN}_summary.png'), dpi=300)
    plt.show()


# %%%%% 3. MSD & fits

df_f = df

stage_order = ['1cell', '8cells', 'blastula']
stage_names = [dict_rename[s] for s in stage_order]
cL = tbA.cL_Set21
stage_color = {stage_order[i]:cL[i] for i in range(len(stage_order))}

list_tifPath = [os.path.join(p, f) for (p, f) in \
             zip(df_f['folder'].to_numpy(), df_f['image_file'].to_numpy())]

list_roifN = df_f['roi_name'].unique().to_numpy()
list_paths_MSD = [get_MSD_files_path(mainDir, lsts=[roifN], lts=[], les=[])[0] for roifN in list_roifN]
list_df_MSD = [pd.read_csv(path_MSD) for path_MSD in list_paths_MSD]
list_paths_pMSD = [get_pMSD_files_path(mainDir, lsts=[roifN], lts=[], les=[])[0] for roifN in list_roifN]
list_df_pMSD = [pd.read_csv(path_pMSD) for path_pMSD in list_paths_pMSD]

fig, ax = plt.subplots(1, 1)
ax.set_xscale('log')
ax.set_yscale('log')

for i in range(len(list_roifN)):
    roi_fN = list_roifN[i]
    df_MSD = list_df_MSD[i]
    T, MSD = df_MSD['lagt'].to_numpy(), df_MSD['msd'].to_numpy()
    idx = df_f[df_f['roi_name'] == roi_fN].index[0]
    stage = df_f.loc[idx, 'stage']
    color = stage_color[stage]
    D, alpha = df_f.loc[idx, 'D_highDt'], df_f.loc[idx, 'k_highDt']
    MSD_fit = 4*D * T**alpha
    text_fit = f'D={D:.1e}' + r' $\alpha$' + f'={alpha:.2f}'
    ax.plot(T, MSD, ls='-', c=color, lw=1)
    ax.plot(T, MSD_fit, ls='--', c=tbA.lighten_color(color, 1.5), lw=0.75, label=text_fit)

ax.legend(fontsize=6)
ax.grid()
plt.show()


list_paths_pMSD = [get_pMSD_files_path(mainDir, lsts=[roifN], lts=[], les=[])[0] for roifN in list_roifN]
list_df_pMSD = [pd.read_csv(path_pMSD) for path_pMSD in list_paths_pMSD]

fig, ax = plt.subplots(1, 1)
ax.set_xscale('log')
ax.set_yscale('log')

for i in range(len(list_roifN)):
    roi_fN = list_roifN[i]
    df_MSD = list_df_pMSD[i]
    T, MSD = df_MSD['lagt'].to_numpy(), df_MSD['msd_mean'].to_numpy()
    idx = df_f[df_f['roi_name'] == roi_fN].index[0]
    stage = df_f.loc[idx, 'stage']
    color = stage_color[stage]
    D, alpha = df_f.loc[idx, 'pair_D_highDt'], df_f.loc[idx, 'pair_k_highDt']
    MSD_fit = 8*D * T**alpha
    text_fit = f'D={D:.1e}' + r' $\alpha$' + f'={alpha:.2f}'
    ax.plot(T, MSD, ls='-', c=color, lw=1)
    ax.plot(T, MSD_fit, ls='--', c=tbA.lighten_color(color, 1.5), lw=0.75, label=text_fit)

ax.legend(fontsize=6)
ax.grid()
plt.show()

# %%%%% 4. Points & cells per condition

list_parm = ['D_lin_highDt', 'k_highDt', 'pair_D_lin_highDt', 'pair_k_highDt']
fig, axes = plt.subplots(2, 2, figsize=(6, 6), layout='compressed', sharey='col')
axes_f = axes.flatten('C')
tbA.setGraphicOptions(mode='print')

for k, parm in enumerate(list_parm):
    
    # parm = 'D_lin_highDt' # 'D_lin_highDt' | 'k_highDt' | 'pair_D_lin_highDt' | 'pair_k_highDt'
    parm_name = dict_rename[parm]
    SHOW_AVG_PER_EMBRYO = True
    JITTER_AMPLI = 0.1
    seed = 66 # lucky number
    rng = np.random.default_rng(seed)
    
    stage_order = ['1cell', '8cells', 'blastula']
    stage_names = [dict_rename[s] for s in stage_order]
    cL = tbA.cL_Set21
    
    df_gc = df.groupby('root_name').agg({'stage':'first', parm:['mean', 'std']}).reset_index()
    df_gc.columns = tbA.flatten_pandas_index(df_gc)
    df_gc = df_gc.rename(columns={'stage_first':'stage'})
    stage_dict = {stage_order[i]:i for i in range(len(stage_order))}
    df_gc['stage_i'] = [stage_dict[s] for s in df_gc['stage'].to_numpy()]
    df_gc['stage_c'] = [cL[i] for i in df_gc['stage_i'].to_numpy()]
    
    ax = axes_f[k]
    
    sns.swarmplot(df, ax=ax, x='stage', y=parm, order=stage_order,
                  hue='stage', hue_order=stage_order, palette=cL, 
                  edgecolor='dimgray', linewidth=0.75, size = 6, alpha=0.75)
    
    if SHOW_AVG_PER_EMBRYO:
        for i in range(len(df_gc)):
            if not df_gc.loc[i, 'stage'] == '1cell':
                jitter = rng.uniform(low=-JITTER_AMPLI, high=+JITTER_AMPLI)
                ax.errorbar(df_gc.loc[i, 'stage_i']+jitter, df_gc.loc[i, parm + '_mean'], 
                            yerr = df_gc.loc[i, parm + '_std'], 
                            ls = '', marker = 'o', c=df_gc.loc[i, 'stage_c'], 
                            mec='k', ms = 8, mew = 1, alpha = 0.6,
                            ecolor='k', elinewidth=1.3, capsize=3,
                            zorder=8)
    
    ax.set_xlim([-0.5, len(stage_order)-0.5])
    ax.grid(axis='y')
    ax.set_ylabel(parm_name)
    ax.set_xticklabels(stage_names)
    
    if k in [2, 3]:
        ax.set_ylim([0, ax.get_ylim()[-1]*1.1])
        ax.set_xlabel('Stage')
    else:
        ax.set_xlabel('')
    
    
fig.savefig(os.path.join(plotDir, 'D-alpha_summary.png'), dpi=300)
plt.show()

# %% --------------------------------------------------------------------------






















# %% EXAMPLE
# These can be ran on the test dataset

# Path_IntraCellTracking = "F://IntraCellTracking//Jiawei_Yolk//"
# Path_IntraCellTracking = os.path.join('F:', 'IntraCellTracking', 'Jiawei_Yolk')
Path_IntraCellTracking = os.path.join(r'C:\Users', 'Joseph', 'Desktop', 'IntraCellTracking', 'Jiawei_Yolk')
# C:\Users\Joseph\Desktop\IntraCellTracking\Jiawei_Yolk

# %%% Paths & Settings

mainDir = os.path.join(Path_IntraCellTracking, 'Example')

srcDir = os.path.join(mainDir, 'Films')
dstDir = os.path.join(mainDir, 'SPT_results')
# Useful line : os.listdir(srcDir)

# print(os.listdir(srcDir))

tifNames = [
    # '60wx_20fps_yolk_1cell_3_C1_CSU642.ome', 
    # '60wx_20fps_yolk_1cell_3_C2_CSU642.ome', 
    # '60wx_20fps_yolk_1cell_3_C3_CSU642.ome', 
    # '60wx_20fps_yolk_1cell_3_C4_CSU642.ome',
    # '60wx_20fps_yolk_8cell_2_CSUF642.ome.tif',
    '60wx_20fps_yolk_blastulal_12_C1_CSU642.ome.tif',
    # '60wx_20fps_yolk_blastulal_12_C2_CSU642.ome',
    ]


tifPaths = [os.path.join(srcDir, tifName) for tifName in tifNames]
fileNames = [fN.split('.')[0] for fN in tifNames]

for tP in tifPaths:
    test = os.path.isfile(tP)
    if not test:
        print(tbA.RED + f'Error: {tP} does not exist' + tbA.NORMAL)

# Image properties
UmPerPix = tbA.UmPerPix_60X_W1
PixPerUm = 1/UmPerPix
FPS = 10

# Parameters for TrackMate
Dict_TrackMate_Settings = {
    'RADIUS_UM' : 0.8, 
    'THRESH_SPOT_QLT' : 0.25,
    'THRESH_LINK_UM' : 0.25, 
    'THRESH_MIN_DURATION' : 30,
    }

# File suffix
# suffix_squareROI = '_listSquareROIs.json'
suffix_contour =  '_handContour'
# suffix_mask = '_cellMask.npy'
suffix_TmTracks = '_TmTracks.xml'
suffix_PyTracks = '_PyTracks.csv'
suffix_DriftCorr = '_XYdrift.txt'
suffix_PyTracks_DriftCorr = '_PyTracks_DC.csv'
suffix_Msd = '_MSD.csv'
suffix_pMsd = '_pMSD.csv'


# %%% Step-by-step pipeline
   

# %%%% 1. Run Trackmate

print(tbA.BRIGHTORANGE + '\n\n2. Running Trackmate' + tbA.NORMAL)
for i in range(len(fileNames)):
    tP, fN = tifPaths[i], fileNames[i]
    
    top = time.time()
    print(tbA.CYAN + f'\nFile {i+1:.0f}/{len(fileNames):.0f} - {fN}...' + tbA.NORMAL)
    
    tifDir, _ = os.path.split(tP)
    listFiles = os.listdir(tifDir)
    listHandContourFiles = [f for f in listFiles if ((suffix_contour in f) and (fN in f))]
    if len(listHandContourFiles) == 0:
        print(tbA.RED + f'Error: No hand-drawn contours found for {fN}' + tbA.NORMAL)
        continue
    
    for hcf in listHandContourFiles:
        str_index = hcf.split('_')[-1].split('.')[0].split('-')[-1]
        idx_contour = int(str_index)
        print(tbA.BLUE + f'\nTracking within contour {idx_contour:.0f}/{len(listHandContourFiles):.0f}...' + tbA.NORMAL)
        hc_df = pd.read_csv(os.path.join(tifDir, hcf), sep='\t', names=['x', 'y'])
        x0, x1 = np.min(hc_df.x), np.max(hc_df.x)
        y0, y1 = np.min(hc_df.y), np.max(hc_df.y)
        BoundingRect = [[y0, x0], [y1, x1]]
        HandContour = np.array([hc_df.y.to_numpy(), hc_df.x.to_numpy()]).T
        
        rawTrackName = fN + f'_roi-{idx_contour:.0f}' + suffix_TmTracks
        
        tbT.pretreat_and_track_NbYolk(
            tP, rawTrackName, dstDir, PixPerUm, 
            Dict_TrackMate_Settings = Dict_TrackMate_Settings,
            time_indices = None, BoundingRect = BoundingRect, 
            Contour = HandContour, buffer_um = 0.5,
            PLOT = True, SHOWPLOT = False, SAVEPLOT = True)

    print(tbA.GREEN + f'\nDone in {time.time()-top:.3f} s' + tbA.NORMAL)
    

# %%%% 2. From Tracks in Trackmate format to Python format 
# -> Use it to compute drift
# -> Select the tracks from ROI if necessary

print(tbA.BRIGHTORANGE + '\n\n2. Tracks formatting step\n' + tbA.NORMAL)
for i in range(len(fileNames)): #len(fileNames)
    tP, fN = tifPaths[i], fileNames[i]
    print(tbA.CYAN + f'File {i+1:.0f}/{len(fileNames):.0f} - {fN}...' + tbA.NORMAL)
    sys.stdout.flush()
    top = time.time()
    
    listHandContourFiles = [f for f in listFiles if ((suffix_contour in f) and (fN in f))]
    if len(listHandContourFiles) == 0:
        print(tbA.RED + f'Error: No hand-drawn contours found for {fN}' + tbA.NORMAL)
        continue
    
    for hcf in listHandContourFiles:
        str_index = hcf.split('_')[-1].split('.')[0].split('-')[-1]
        idx_contour = int(str_index)
        fN_roi = fN + f'_roi{idx_contour:.0f}'
        TmTracksName = fN_roi + suffix_TmTracks
        PyTracksName = fN_roi + suffix_PyTracks
        
        print(tbA.BLUE + f'\nLooking at ROI {idx_contour:.0f}/{len(listHandContourFiles):.0f}...' + tbA.NORMAL)
        
        img_0 = tbA.load_stack_region(tP, time_indices=[0])[0]
        
        hc_df = pd.read_csv(os.path.join(tifDir, hcf), sep='\t', names=['x', 'y'])
        x0, x1 = np.min(hc_df.x), np.max(hc_df.x)
        y0, y1 = np.min(hc_df.y), np.max(hc_df.y)
        BoundingRect = [[y0, x0], [y1, x1]]
        HandContour = np.array([hc_df.y.to_numpy(), hc_df.x.to_numpy()]).T
        
        TmTracks = tbA.import_TrackMate_tracks(os.path.join(dstDir, TmTracksName))
        
        print(tbA.ORANGE + '1. Making clean tracks' + tbA.NORMAL)
        df = tbA.rawTracks_2_cleanTracks(
            TmTracks, dstDir, PyTracksName,
            HandContour, PixPerUm,
            edge_buffer_cutoff_um = 0, nPoints_cuttoff = 30,
            RefImg = img_0, 
            PLOT = False, SHOWPLOT = False, SAVEPLOT = False,
            )
        
        print(tbA.ORANGE + '2. Correcting Drift' + tbA.NORMAL)
        df2, Dxy_corr = tbA.correct_drift_in_Tracks(
            df, fN_roi, tP, dstDir, PixPerUm, FPS, 
            PLOT = True, SHOWPLOT = False, SAVEPLOT = True, 
            export_image = False, BoundingRect = BoundingRect,
            )
        
        driftArrayName = fN_roi + suffix_DriftCorr
        np.savetxt(os.path.join(dstDir, driftArrayName), Dxy_corr)
        
        dcTrackName = fN_roi + suffix_PyTracks_DriftCorr
        df2.to_csv(os.path.join(dstDir, dcTrackName), sep='\t')
        
    print(tbA.GREEN + f' Done in {time.time()-top:.3f} s' + tbA.NORMAL)
    sys.stdout.flush()


    
# %%%% 3. From Tracks in Python format to MSD and pairMSD

#### Helper fit function
def fit_Nd_msd(T_axis, MSD_values, iLow, iHigh, 
               Nd=2, fits_list = ['lin', 'full', 'lowDt', 'highDt', 'lin_highDt']):
    """
    Fit the standard set of MSD metrics on a d-D MSD curve.
    (MSD_1D = 2·D·Δt | MSD_2D = 4·D·Δt).
    Returns a dict of fit results.
    """
    res = {}
    valid = np.isfinite(MSD_values) & (MSD_values > 0)
    res_keys = []
    if 'lin' in fits_list:
        res_keys += ['D_lin']
    if 'full' in fits_list:
        res_keys += ['k_full', 'D_full',]
    if 'lowDt' in fits_list:
        res_keys += ['k_lowDt', 'D_lowDt',]
    if 'highDt' in fits_list:
        res_keys += ['k_highDt', 'D_highDt']
    if 'lin_highDt' in fits_list:
        res_keys += ['D_lin_highDt']
    if ('highDt' in fits_list) and ('lowDt' in fits_list):
        res_keys += ['tc']
    
    if valid.sum() < 6:
        for key in res_keys:
            res[key] = np.nan
        return res

    T   = T_axis[valid]
    MSD = MSD_values[valid]
    k_dim = int(2*Nd)

    # Linear fit – full range
    if 'lin' in fits_list:
        try:
            parms, _ = tbA.fitLineHuber(T, MSD, with_intercept=False)
            res['D_lin'] = parms[0] / k_dim
        except Exception:
            res['D_lin'] = np.nan

    # Log-log fit – full range
    if 'full' in fits_list:
        try:
            parms, _ = tbA.fitLineHuber(np.log(T), np.log(MSD), with_intercept=True)
            b, a = parms
            res['k_full'] = a
            res['D_full'] = np.exp(b) / k_dim
        except Exception:
            res['k_full'] = res['D_full'] = np.nan

    # Log-log fit – low-Δt range
    if 'lowDt' in fits_list:
        valid_low = np.isfinite(MSD_values[:iLow]) & (MSD_values[:iLow] > 0)
        T_low, MSD_low = T_axis[:iLow][valid_low], MSD_values[:iLow][valid_low]
        if len(T_low) >= 3:
            try:
                # parms, _ = ufun.fitLineHuber(np.log(T_low), np.log(MSD_low), with_intercept=True)
                # b, a = parms
                parms = np.polyfit(np.log(T_low), np.log(MSD_low), 1)
                a, b = parms
                res['k_lowDt'] = a
                res['D_lowDt'] = np.exp(b) / k_dim
            except Exception:
                res['k_lowDt'] = res['D_lowDt'] = np.nan
        else:
            res['k_lowDt'] = res['D_lowDt'] = np.nan

    # Linear + log-log fits – high-Δt range
    if 'highDt' in fits_list:
        valid_high = np.isfinite(MSD_values[iHigh:]) & (MSD_values[iHigh:] > 0)
        T_high, MSD_high = T_axis[iHigh:][valid_high], MSD_values[iHigh:][valid_high]
        if len(T_high) >= 6:
            try:
                parms, _ = tbA.fitLineHuber(T_high, MSD_high, with_intercept=False)
                res['D_lin_highDt'] = parms[0] / k_dim
            except Exception:
                res['D_lin_highDt'] = np.nan
            try:
                # parms, _ = ufun.fitLineHuber(np.log(T_high), np.log(MSD_high), with_intercept=True)
                # b, a = parms
                parms = np.polyfit(np.log(T_high), np.log(MSD_high), 1)
                a, b = parms
                res['k_highDt'] = a
                res['D_highDt'] = np.exp(b) / k_dim
            except Exception:
                res['k_highDt'] = res['D_highDt'] = np.nan
        else:
            res['D_lin_highDt'] = res['k_highDt'] = res['D_highDt'] = np.nan

    # Cross-over time
    if ('highDt' in fits_list) and ('lowDt' in fits_list):
        try:
            res['tc'] = (res['D_lowDt'] / res['D_highDt']) ** \
                        (1 / (res['k_highDt'] - res['k_lowDt']))
        except Exception:
            res['tc'] = np.nan

    return(res)
#### END Helper fit function


#### Helper plot function
def plot_MSD(data_MSD):    
    fig, ax = plt.subplots(1, 1, figsize=(7, 5), layout='constrained')
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    Roi_idx = data_MSD['Roi_idx']

    ColorList = list(sns.color_palette("husl", len(Roi_idx)))
    
    for i in range(len(Roi_idx)):
        idx = Roi_idx[i]
        T, MSD = data_MSD['T'][i], data_MSD['MSD'][i]
        res_fit = data_MSD['res_fit'][i]
    
        ax.plot(T, MSD, label=f'ROI_{idx:.0f}', color=ColorList[i], 
                marker='o', markersize=3, alpha=0.85)
        
        D_linear = res_fit['D_lin']
        D_linear_highDt = res_fit['D_lin_highDt']
        k_full = res_fit['k_full']
        D_full = res_fit['D_full']
        k_lowDt = res_fit['k_lowDt']
        D_lowDt = res_fit['D_lowDt']
        k_highDt = res_fit['k_highDt']
        D_highDt = res_fit['D_highDt']
        
        Tc = (D_lowDt/D_highDt)**(1/(k_highDt-k_lowDt))
        
    Xp1 = np.array([1e-1, 5e-1])
    Xp2 = np.array([1, 2])
    ax.plot(Xp1, 10e-3*Xp1**0.5, color = 'gray', ls=':', label=r'$y \propto x^{1/2}$')
    ax.plot(Xp2, 0.15e-1*Xp2**1, color = 'gray', ls='--', label=r'$y \propto x^{1}$')
    ncols = 1 + (len(fileNames)//18)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), 
              fontsize=8, ncols=ncols)
    ax.grid()
    ax.set_ylabel('MSD (µm²)')
    ax.set_xlabel(r'$\Delta t$ (s)')
    # ax.set_xlim([0.4e-1, 0.6e1])
    # ax.set_ylim([2e-3, 0.5e0])
    
    plt.show()
#### END Helper plot function

def NByolk_msd_compute(tifNames, dstDir, res_file_path,
                       PixPerUm, FPS, 
                       max_Dt_s, lowDt_upper, highDt_lower,
                       Do_MSD = True, Do_PairMSD = False):
    
    fileNames = [fN.split('.')[0] for fN in tifNames]
    # tifPaths = [os.path.join(srcDir, tifName) for tifName in tifNames]
    
    fits_list = ['lin', 'full', 'lowDt', 'highDt', 'lin_highDt']
    
    for i in range(len(fileNames)):
        tN, fN = tifNames[i], fileNames[i]
        # tP = tifPaths[i]
        print(tbA.CYAN + f'\nFile {i+1:.0f}/{len(fileNames):.0f} - {fN}' + tbA.NORMAL)
           
    
        #### Import tracks, run trackpy.emsd, fit MSD
        if Do_MSD:
            print(tbA.BRIGHTORANGE + '4. MSD compute & fit step' + tbA.NORMAL)
            data_MSD = {'Roi_idx':[], 'T':[], 'MSD':[], 'res_fit':[]}
            
            listHandContourFiles = [f for f in listFiles if ((suffix_contour in f) and (fN in f))]
            if len(listHandContourFiles) == 0:
                print(tbA.RED + f'Error: No hand-drawn contours found for {fN}' + tbA.NORMAL)
                continue
            
            for hcf in listHandContourFiles:
                str_index = hcf.split('_')[-1].split('.')[0].split('-')[-1]
                idx_contour = int(str_index)
                fN_roi = fN + f'_roi{idx_contour:.0f}'
                trackName = fN_roi + suffix_PyTracks_DriftCorr
                
                print(tbA.BLUE + f'---> Looking at ROI {idx_contour:.0f}/{len(listHandContourFiles):.0f}...' + tbA.NORMAL)
    
                # msdName = fN + 'xxx' + '.csv'
                # msdFitsName = fN + 'xxx' + '.csv'
                
                df = pd.read_csv(os.path.join(dstDir, trackName), sep='\t')
                # msd_N_tracks = len(df['particle'].unique())
                
                max_lagtime = int(max_Dt_s * FPS)
                res_emsd = tp.motion.emsd(df, 1/PixPerUm, FPS, max_lagtime=max_lagtime).reset_index()
                # res_emsd.to_csv(os.path.join(Dict_rP['dir_msd'], msdName), index=False, sep='\t')
                
                T, MSD = res_emsd['lagt'].values, res_emsd['msd'].values
                iLow = tbA.findFirst(lowDt_upper, T) + 1
                iHigh = tbA.findFirst(highDt_lower, T)
    
                res_MSDfit = fit_Nd_msd(T, MSD, iLow, iHigh, Nd=2)
                
                data_MSD['Roi_idx'].append(idx_contour)
                data_MSD['T'].append(T)
                data_MSD['MSD'].append(MSD)
                data_MSD['res_fit'].append(res_MSDfit)
                
            plot_MSD(data_MSD)
                
                
        #### PairMSD --- TBD
        if Do_PairMSD:
            pass
        
    return(data_MSD)
        
# -------------------------
#### Run the function

max_Dt_s = 10
lowDt_upper = 0.5
highDt_lower = 1.0

data_MSD = NByolk_msd_compute(tifNames, PixPerUm, FPS, 
                    max_Dt_s, lowDt_upper, highDt_lower,
                    Do_MSD = True, Do_PairMSD = False)        

    
# %% ---



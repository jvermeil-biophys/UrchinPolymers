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
# import matplotlib as mpl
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
        
        rawTrackName = fN + f'_roi{idx_contour:.0f}' + suffix_TmTracks
        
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

def NByolk_msd_compute(tifNames, dstDir, PixPerUm, FPS, 
                       max_Dt_s, lowDt_upper, highDt_lower,
                       Do_MSD = True, Do_PairMSD = False):
    
    fileNames = [fN.split('.')[0] for fN in tifNames]
    # tifPaths = [os.path.join(srcDir, tifName) for tifName in tifNames]
    
    
    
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



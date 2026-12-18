#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 22:54:19 2026

@author: henry
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
#import matplotlib
import colorcet

    
#%%

# 1) have dictionary with keys for dataset then for D containing
# - to contain maybe the moments of the accepted pseudoposteriors
# maybe try with full list and if it's too large then just combine the moments...
# 2) another dictionary with feature size for each key
# 

# settings and source data:
experiment_name = '261027-2M-exp'
noise_stdev = 0 # assumed same = 0 for all these
config_name = 'Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-'

# from each chain separately take TOP this proportion
take_top_prop = 0.05

# first trough to subsequent peak:
feature_size = {
                'Wit-Fig4-6-0_2':0.08,
                'Wit-Fig4-7-0_1':0.15,
                'Wit-Fig4-6-0_1':0.21,
                'Wit-Fig4-5-0_1':0.25,
                'Wit-Fig4-6-0_025':0.46,
                }
og_sources = list(feature_size.keys())
Ds = [1,2,3] # assumed same for each og_file
Rs = [i for i in range(5)] # assumed same for each combination of D and og_file

# container for pseudoposteriors AVERAGES (pps); first key is og_source, second is D
pps = {x: {y: {} for y in Ds} for x in og_sources} # woo nifty and it works haha!

for og_source in og_sources:
    for D in Ds:
        this_pps = []
        for R in Rs:
            filename = (experiment_name + '_std' + str(noise_stdev).replace('.','p') + '_' + og_source + '_' + config_name 
                        + '_D' + str(D) + '_R' + str(R) + '_accepted_log_posterior.pickle')
            with open(filename, 'rb') as filestream:
                temp = pickle.load(filestream)
                temp.sort() # ascending - first part is lower negative posteriors ie better models
                temp = temp[:int(take_top_prop*len(temp))]
                this_pps.extend(temp)
        pps[og_source][D] = np.mean(this_pps)
        
# just values and minimums (all should be negative so minimum has largest modulus, will be used to normalise)        
pp_vals = [pps[x][y] for x in og_sources for y in Ds]        
factor = abs(min(pp_vals))
# ok now turn this into meshgrid... or not
#%%

# global plotting settings (works locally):
fontsize = 6
plt.rcParams.update({'font.size': fontsize})
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.labelpad'] = -10
plt.rcParams['axes.linewidth'] = 0.25
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['xtick.major.width'] = 0.25
plt.rcParams['ytick.major.width'] = 0.25
plt.rcParams['grid.linewidth'] = 0.25
single_col_figsize=(3.41,2)
single_col_tall_figsize=(3.41,4)
single_col_square_figsize=(3.41,3.41)
bigger_figsize = (4,4)

colours = colorcet.glasbey_dark[:15]
human_labels = {"Wit-Fig4-5-0_1": '5\n0.1',
                "Wit-Fig4-6-0_025": '6\n0.025',
                "Wit-Fig4-6-0_1": '6\n0.1',
                "Wit-Fig4-6-0_2": '6\n0.2',
                "Wit-Fig4-7-0_1": '7\n0.1'}
colours_datasets = {x: colours[i] for i, x in enumerate(human_labels)}



#%%
# plot - lines:
if True:
    plt.figure(figsize=bigger_figsize)
    ax = plt.axes(projection ='3d')
    ax.view_init(20, -72, 2) # elevation, azimuth, roll
    plt.xticks(ticks = Ds)
    ax.set_xlabel(r'$D$')
    ax.set_ylabel('feature size')
    ax.set_zlabel('relative loss', rotation=90)
    ax.set_xlim(min(Ds), max(Ds))
    ax.set_ylim(min(fss := [feature_size[x] for x in feature_size.keys()]), max(fss))
    ax.tick_params(axis='x', which='major', pad=-5)
    ax.tick_params(axis='y', which='major', pad=-5)
    ax.tick_params(axis='z', which='major', pad=-3.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    for i, og_source in enumerate(reversed(og_sources)):
        zs = [pps[og_source][D]/factor + 0*feature_size[og_source] for D in Ds]
        ys = [feature_size[og_source] for D in Ds]
        #plt.plot(Ds, ys, zs, '-', label = str(feature_size[og_source]), linewidth = 0.5, alpha = 1)
        ax.plot3D(Ds, ys, zs, '-', label = og_source, linewidth = 0.5, alpha = 1, color = colours_datasets[og_source]) # working well!
        #plt.legend(title='dataset')
        # gridlw = 10
        # ax.xaxis.gridlines.set_lw(gridlw)
        # ax.yaxis.gridlines.set_lw(gridlw)
        # ax.zaxis.gridlines.set_lw(gridlw)
    plt.savefig('D-minishing_top_' + str(take_top_prop) + 'proportion_each_chain_lines.svg', dpi = 1000, bbox_inches='tight')
    
    
#%%
# plot - bars:
if True:
    plt.figure(figsize=bigger_figsize)
    ax = plt.axes(projection ='3d')
    #ax.view_init(20, -72, 2) # elevation, azimuth, roll
    plt.xticks(ticks = Ds)
    ax.set_xlabel(r'$D$')
    ax.set_ylabel('feature size')
    ax.set_zlabel('relative loss', rotation=90)
    ax.set_xlim(min(Ds), max(Ds))
    ax.set_ylim(min(fss := [feature_size[x] for x in feature_size.keys()]), max(fss))
    ax.tick_params(axis='x', which='major', pad=-5)
    ax.tick_params(axis='y', which='major', pad=-5)
    ax.tick_params(axis='z', which='major', pad=-3.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlim((0.5,3.5))
    global_z_min = min([pps[og_source][D]/factor + 0*feature_size[og_source] for D in Ds for og_source in og_sources])
    for i, og_source in enumerate(reversed(og_sources)):
        zs = [pps[og_source][D]/factor + 0*feature_size[og_source] for D in Ds]
        ys = [feature_size[og_source] for D in Ds] # repeating y coordinates for this one layer at constant y
        #plt.plot(Ds, ys, zs, '-', label = str(feature_size[og_source]), linewidth = 0.5, alpha = 1)
        # ax.bar3d(x = [x-0.25 for x in Ds], y = ys, z = zs, # actually this is the bottom for z
        #          dx = 0.5, dy = 0, dz = [global_z_min for x in zs], # tops for z
        #          shade = True, lightsource = None, 
        #          label = og_source, linewidth = 0.5, alpha = 0.5, color = colours_datasets[og_source])
        ax.bar(Ds, zs, zs = feature_size[og_source], zdir = 'y',
               label = og_source, alpha = 0.5, color = colours_datasets[og_source],
               width = 0.1)
        
        #plt.legend(title='dataset')
        # gridlw = 10
        # ax.xaxis.gridlines.set_lw(gridlw)
        # ax.yaxis.gridlines.set_lw(gridlw)
        # ax.zaxis.gridlines.set_lw(gridlw)
    plt.savefig('D-minishing_top_' + str(take_top_prop) + 'proportion_each_chain_bars.svg', dpi = 1000, bbox_inches='tight')
    

#%%
# plot - combined:
# plot - bars:
if True:
    plt.figure(figsize=bigger_figsize)
    ax = plt.axes(projection ='3d')
    #ax.view_init(20, -72, 2) # elevation, azimuth, roll
    plt.xticks(ticks = Ds)
    ax.set_xlabel(r'$D$')
    ax.set_ylabel('feature size')
    ax.set_zlabel('relative loss', rotation=90)
    ax.set_xlim(min(Ds), max(Ds))
    ax.set_ylim(min(fss := [feature_size[x] for x in feature_size.keys()]), max(fss))
    ax.tick_params(axis='x', which='major', pad=-5)
    ax.tick_params(axis='y', which='major', pad=-5)
    ax.tick_params(axis='z', which='major', pad=-3.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlim((1,3))
    global_z_min = min([pps[og_source][D]/factor + 0*feature_size[og_source] for D in Ds for og_source in og_sources])
    for i, og_source in enumerate(reversed(og_sources)):
        zs = [pps[og_source][D]/factor + 0*feature_size[og_source] for D in Ds]
        ys = [feature_size[og_source] for D in Ds] # repeating y coordinates for this one layer at constant y
        #plt.plot(Ds, ys, zs, '-', label = str(feature_size[og_source]), linewidth = 0.5, alpha = 1)
        # ax.bar3d(x = [x-0.25 for x in Ds], y = ys, z = zs, # actually this is the bottom for z
        #          dx = 0.5, dy = 0, dz = [global_z_min for x in zs], # tops for z
        #          shade = True, lightsource = None, 
        #          label = og_source, linewidth = 0.5, alpha = 0.5, color = colours_datasets[og_source])
        ax.bar(Ds, zs, zs = feature_size[og_source], zdir = 'y',
               label = og_source, alpha = 0.6, color = colours_datasets[og_source],
               width = 0.05)
        
        #plt.legend(title='dataset')
        # gridlw = 10
        # ax.xaxis.gridlines.set_lw(gridlw)
        # ax.yaxis.gridlines.set_lw(gridlw)
        # ax.zaxis.gridlines.set_lw(gridlw)
    for i, og_source in enumerate(reversed(og_sources)):
        zs = [pps[og_source][D]/factor + 0*feature_size[og_source] for D in Ds]
        ys = [feature_size[og_source] for D in Ds]
        #plt.plot(Ds, ys, zs, '-', label = str(feature_size[og_source]), linewidth = 0.5, alpha = 1)
        ax.plot3D(Ds, ys, zs, '-', label = og_source, linewidth = 0.5, alpha = 0.6, color = colours_datasets[og_source]) # working well!
        #plt.legend(title='dataset')
        # gridlw = 10
        # ax.xaxis.gridlines.set_lw(gridlw)
        # ax.yaxis.gridlines.set_lw(gridlw)
        # ax.zaxis.gridlines.set_lw(gridlw)
    plt.savefig('D-minishing_top_' + str(take_top_prop) + 'proportion_each_chain_combined_test.svg', dpi = 1000, bbox_inches='tight')
        
        
        
    
    
    
    
# 261027-2M-exp_std0_Wit-Fig4-7-0_1_Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-_D1_R3_accepted_log_posterior.pickle

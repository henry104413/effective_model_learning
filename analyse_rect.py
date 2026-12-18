#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Effective model learning
@author: Henry (henry104413)

Finds correlations for across selected clusters of models.
"""

# CHANGE: POSTERIORS NO LONGER SAVED - SWAP FOR IMPORTING LOG LIKELIHOODS PRIORS AND SUMMING 

import pandas as pd
import pickle
import seaborn
import matplotlib.pyplot as plt
#import matplotlib
import colorcet
import numpy as np
import random
import copy
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

import configs
import learning_model
from definitions import observable_shorthand2pretty as ops_longlabels, ops

# global plotting settings (works locally):
fontsize = 6
plt.rcParams.update({'font.size': fontsize})
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.labelpad'] = -0
plt.rcParams['axes.linewidth'] = 0.25
plt.rcParams['xtick.major.width'] = 0.25
plt.rcParams['ytick.major.width'] = 0.25
single_col_figsize=(3.41,2)
single_col_tall_figsize=(3.41,4)
single_col_square_figsize=(3.41,3.41)
compact=(2.5,2.5)
#colours = list(matplotlib.colormaps['Set1'].resampled(9)(range(9)))
colours = colorcet.glasbey_dark[:15]
inset_figsize=(1.5,1)


#%%
# # to try on cluster -- doesn't seem to work:
# plt.rcParams['font.family'] = 'serif'
# plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']


# settings:
experiment_name = '261208-4M'
noise_stdev = 0.05 # set None if not included in file name
D = 2
Rs = [i for i in range(100)] # for D2
og_source = 'Wit-Fig4-6-0_025'
config_name = 'Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-'
if False: Rs_tag = ''.join([x + ',' for x in map(str, Rs)])[:-1] # lists all Rs - may crash if file name too long
if len(Rs)>1: Rs_tag = str(Rs[0]) + 'thru' + str(Rs[-1]) 
else: Rs_tag = str(Rs[0])
clustering_name = 'e1000'
chosen_k = 5 #
correlation_hierarchical_clustering_thresholds = [0.7, 0.5]
target_data_pickle_file = (
    'simulated-std' + str(noise_stdev).replace('.', 'p')
    + '_250810-batch_Wit-Fig4-6-0_025_Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-_D2_R2_best.pickle.py')

# consequent setup:
hyperparams = configs.get_hyperparams(config_name)
if noise_stdev or True:
    experiment_name += '_std' + str(noise_stdev).replace('.','p')
experiment_name += '_' + og_source
output_name = (experiment_name + '_' + config_name + '_D' + str(D) + '_Rs' + Rs_tag + '_'
               + clustering_name + '_k' + str(chosen_k) + '_select')

# import lists of models in each cluster (currenlty not centres though),
# and example model (for parameter labels):
example_model_file = experiment_name + '_' + config_name + '_D' + str(D) + '_R' + str(Rs[0]) + '_best.pickle'
with open(example_model_file, 'rb') as filestream:
    example_model = pickle.load(filestream)
models_by_clusters_file = (experiment_name + '_' + config_name + '_D' + str(D) + '_Rs' + Rs_tag + '_'
            + clustering_name + '_k' + str(chosen_k) + '_combined_assignments.pickle')
with open(models_by_clusters_file, 'rb') as filestream:
    models_by_clusters = pickle.load(filestream)

_, labels, labels_latex = example_model.vectorise_under_library(hyperparameters = hyperparams)

# also import points, assignments, and outputs_each_k for centres below:
source_base = experiment_name + '_' + config_name + '_D' + str(D) + '_Rs' + Rs_tag + '_' + clustering_name
outputs_each_k_file = (experiment_name + '_' + config_name + '_D' + str(D) + '_Rs' + Rs_tag + '_'
            + clustering_name + '_outputs_each_k.pickle')
with open(source_base + '_points.pickle', 'rb') as filestream:
    points = pickle.load(filestream)
with open(outputs_each_k_file, 'rb') as filestream:
    outputs_each_k = pickle.load(filestream)
assignments = list(outputs_each_k[chosen_k]['assignments'])
with open(source_base + '_log_likelihoods_priors.pickle', 'rb') as filestream:
    log_likelihoods_priors = pickle.load(filestream)
posteriors = [x[0] + x[1] for x in log_likelihoods_priors]

unit = 'MHz'

# RECTIFICATION (rescaling) of specific model parameters -- here all couplings to squares of parameter values:
# models for rectification are in:
# models_by_clusters
# points
# points is directly list of models, models_by_clusters is a dictionary of such lists
if False:
    rect_mask = [(',' in x) for x in labels] # mask list of same length as each model, picks out couplings
    for c in models_by_clusters.keys():
        for j, m in enumerate(models_by_clusters[c]): # j is index of model 
            for i, flag in enumerate(rect_mask): # i is index of parameter (to match flag checking if it's a coupling)
                if flag:
                    models_by_clusters[c][j][i] = models_by_clusters[c][j][i]**2
    for j, m in enumerate(points): # j is index of model
        for i, flag in enumerate(rect_mask): # i is index of parameter (to match flag checking if it's a coupling)
            if flag:
                points[j][i] = points[j][i]**2

# note: files needed for import given a choice of k are:
# lowest R best model pickle (for extracting process labels)
# combined_assignments pickle for that k
# points (as subsampled and vectorised - prior to choice of k)
# outputs for ks (contain assignments but also metrics for all k's - maybe redundant)
# log likelihood priors pickle (independent of k again - maybe redundant)

# !!! TO DO: check that posteriors use the correct temperature in calculation from log likelihood and prior


#%%
clusters_popularity = [len(models_by_clusters[x]) for x in models_by_clusters]
# note: used in weighting for dynamics prediction as well
if True:
    # bar plot of clusters' popularity:
    plt.figure(figsize=inset_figsize)
    plt.bar(list(models_by_clusters.keys()), [x/sum(clusters_popularity) for x in clusters_popularity],
            color = 'navy', width = 0.8)
    
    
    plt.xlabel('cluster')
    plt.xticks(list(range(chosen_k)), labels = [str(x) for x in list(range(chosen_k))])
    plt.ylabel('relative population')
    plt.savefig(output_name + '_cluster_popularity' + '.svg', 
                dpi = 1000, bbox_inches='tight')
    
    # ordering of clusters by popularity in DESCENDING order:
    clusters_by_pop_desc = sorted(range(len(clusters_popularity)), 
                                   key = lambda i: clusters_popularity[i], reverse=True)
    # note: no need to now order clusters labels by this
    # ordering and ordered set equivalent here because cluster labels are a range(0, chosen_k)


#%% also plot dynamics comparison for cluster centres and champions
# !!! DEPRECATED SECTION

if not True: 
    
    # import dictionary of ts, sx, sy, sz observable values: 
    # (sx equal to original and rest simulated, all with noise with std = 0.01)    
    with open('simulated_250810-batch_Wit-Fig4-6-0_025_Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-_D2_R2_best.pickle.py',
              'rb') as filestream:
        # !!! THIS IS NO LONGER UP TO DATE - now taking target data based on noise stdev
        simulated_data = pickle.load(filestream)    
    ts, sx, sy, sz = [simulated_data[x] for x in ['ts', 'sx', 'sy', 'sz']]
            
    # target data:
    # (encapsulate datasets and corresponding observable labels into lists)
    measurement_datasets = [sx, sy, sz]
    measurement_observables = ['sigmax', 'sigmay', 'sigmaz']
    evaluation_observables = ['sigmax', 'sigmay']
    
    # ts for evaluating models at for comparison with target:
    evaluation_ts = ts

    
    # centres file (now pickle with centres for all ks - could also use specific k csv centres file)
    clusters_centres = outputs_each_k[chosen_k]['centres']
    # note: clusters_centres is np array with rows for clusters and columns for parameters
    
    # turn into models and do dynamics comparison of centres vs target datasets: 
    centres_datasets = {'sx': [], 'sy': [], 'sz':[]}
    centre_model = learning_model.LearningModel()
    for c, centre in enumerate([list(clusters_centres[x,:]) for x in range(clusters_centres.shape[0])]):
        vectorised_centre = (centre, labels, labels_latex)
        centre_model.configure_to_params_vector(vectorised_centre, 
                                                D = D,  
                                                qubit_initial_state = ops['plus'],
                                                defect_initial_state = ops['mm'])
        temp = centre_model.calculate_dynamics(evaluation_ts, observable_ops = evaluation_observables)
        for o, op in enumerate(centres_datasets.keys()):
            centres_datasets[op].append(temp[o])
            plt.figure(figsize=single_col_figsize)
            plt.xlabel(r't ($\mu s$)')
            plt.ylabel(ops_longlabels[op])
            plt.ylim([-1, 1])
            #plt.plot(ts, simulated_data[op], 'b.', markersize = 1, label = 'target')
            plt.errorbar(ts, simulated_data[op], yerr = noise_stdev, fmt = 'b.', ecolor = 'b', markersize = 1, label = 'target')
            plt.plot(evaluation_ts, centres_datasets[op][c], 
                     'r-', linewidth = 1, alpha = 0.7, label = 'model')
            plt.legend()
            plt.title('cluster centre ' + str(c))
            plt.savefig(output_name + '_C' + str(c) + '_centre_' + str(op) + '_comparison' + '.svg', 
                        dpi = 1000, bbox_inches='tight')
        
    # also do the same for cluster champions - find, turn into models and do comparison vs target datasets: 
    # note: currently based on posterior (can also do loss):
    champions = {}
    champ_posteriors = {}
    champion_model = learning_model.LearningModel()
    champions_datasets = {'sx': [], 'sy': [], 'sz':[]}
    for c in range(chosen_k):
    
        # find highest posterior and corresponding parameter vector (point) for each cluster assignment c
        champion, posterior, assignment = max(filter(lambda x: x[2] == c, zip(points, posteriors, assignments)),
                                            key = lambda x: x[1])
        champions[assignment] = champion
        champ_posteriors[assignment] = posterior
        
        vectorised_champion = (champion, labels, labels_latex)
        champion_model.configure_to_params_vector(vectorised_champion, 
                                                D = D,  
                                                qubit_initial_state = ops['plus'],
                                                defect_initial_state = ops['mm'])
        temp = champion_model.calculate_dynamics(evaluation_ts, observable_ops = evaluation_observables)
        for o, op in enumerate(champions_datasets.keys()):
            champions_datasets[op].append(temp[o])
            plt.figure(figsize=single_col_figsize)
            plt.xlabel(r't ($\mu s$)')
            plt.ylabel(ops_longlabels[op])
            plt.ylim([-1, 1])
            plt.errorbar(ts, simulated_data[op], yerr = noise_stdev, fmt = 'b.', ecolor = 'b', markersize = 1, label = 'target')
            plt.plot(evaluation_ts, champions_datasets[op][c], 
                     'r-', linewidth = 1, alpha = 0.7, label = 'model')
            plt.legend()
            plt.title('cluster champion ' + str(c))
            plt.savefig(output_name + '_C' + str(c) + '_champion_' + str(op) + '_comparison' + '.svg',
                        dpi = 1000, bbox_inches='tight')
        
    # overall champion:
    # champion, posterior = max(zip(points, posteriors), key = lambda x: x[1])    
    
        

#%%
# find correlations, dendrograms, and clustered parameters in selected cluster combinations
# for now: do doing 1) all and 2) most popular cluster

if True:
    compact=(2.5,2.5)
    cmap = 'RdBu' # 'RdBu' or 'PiYG' are good
    
    # list of lists, each inner list for combinations of cluster to analyse together: 
    cluster_combinations = []
    
    # lists of clusters to show in upper and lower triangulars in split correlation matrix
    CML_clusters = [1] # upper
    CMU_clusters = [4] # lower
    # use (list(models_by_clusters.keys())) for all clusters
    
    # each separately - CURRENTLY DISABLED:
    if not False:
        cluster_combinations.extend([x] for x in (models_by_clusters.keys()))
    # all together: 
    cluster_combinations.append(list(list(models_by_clusters.keys())))
    # most populare cluster:
    cluster_combinations.append(clusters_by_pop_desc[0:1])
    # cluster_combinations = [[0]]
     
    for cluster_combination in cluster_combinations:
        # find and save correlations for this cluster combination
        Cs_tag = ''.join([str(x) + ',' for x in cluster_combination])[:-1]
        
        # collect all present values for each parameter: 
        parameter_lists = {name: [] for name in labels} 
        # note: key for each parameter, each entry then list of values of that parameter across relevant models
        for cluster in cluster_combination:
        # go over all clusters in this cluster combination
            this_cluster_models = models_by_clusters[cluster]
            for model in this_cluster_models: 
            # go over all models in this cluster
                for j, value in enumerate(model):
                    # go over all paramters of this model and add each to list of all values of that parameter
                    parameter_lists[labels[j]].append(model[j])
        
        # parameter values dataframe, as well as correlation, dissimilarity, and linkage matrices:            
        data = pd.DataFrame(data = parameter_lists, columns = labels[:]) # columns! ?? is it still now without energies??
        # note: assuming only one system, replace with nicer labels:
        labels_cmat = [x.replace('S1','S') for x in labels_latex]
        for i in range(len(labels_cmat)):
            labels_cmat[i] = labels_cmat[i].replace(',', ' ')#'$\\leftrightarrow$')
            for j in range(10):
                labels_cmat[i] = labels_cmat[i].replace('V' + str(j), 'V' + '$_' + str(j) + '$')
        data = data.rename(columns = {labels[i]: labels_cmat[i] for i in range(len(labels))})
        CM = data.corr()
        dissimilarity = 1 - abs(CM)
        Z = linkage(squareform(dissimilarity), 'complete')
        
        if cluster_combination == CML_clusters: CML = copy.deepcopy(CM)
        if cluster_combination == CMU_clusters: CMU = copy.deepcopy(CM)
        
        if False:
        # cluster combinations - currently all individually as well as all together
            # plot correlation matrix:
            plt.figure(figsize=compact)
            ax = seaborn.heatmap(CM, annot=False, cmap=cmap, fmt='.2f', linewidths=0.5, vmin = -1, vmax = 1,
                                 xticklabels=True, yticklabels=True,
                                 square=True,
                                 #mask= np.triu(np.ones_like(CM, dtype=bool), k=1), # to just show triangle!!
                                 cbar_kws={'orientation': 'horizontal',
                                           'location': 'top',
                                           'pad': 0.02,})
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(pad=1)
            cbar.set_label('correlation', labelpad=2)
            
            # colormaps: coolwarm, PiYG
            plt.savefig(output_name + '_Cs' + Cs_tag + '_mat.svg', dpi = 1000, bbox_inches='tight')
        
            # hierarchical clustering:
            
            # plot dendrogram: 
            with plt.rc_context({'lines.linewidth': 0.5}):
                plt.figure(figsize=compact)
                #plt.gca().tick_params(axis='y', rotation=0)
                dendrogram(Z, labels=data.columns, orientation='right'
                           ,leaf_rotation=0
                           ,leaf_font_size=fontsize
                           , color_threshold = 0 # default: 0.7*max(Z[:,2])
                           , above_threshold_color = 'purple'
                           )
                plt.xlabel('dissimilarity')
                plt.savefig(output_name + '_Cs' + Cs_tag + '_dendrogram.svg', dpi = 1000, bbox_inches='tight')
            
        # plot correlation matrix with clustered parameters
        # note: now clustering parameters not models!!
        if not True:
            for threshold in correlation_hierarchical_clustering_thresholds:
                flattened_dendrogram_labels = fcluster(Z, threshold, criterion='distance')
                
                # indices to sort labels
                labels_order = np.argsort(flattened_dendrogram_labels)
                
                # new dataframe with sorted columns
                for idx, i in enumerate(data.columns[labels_order]):
                    if idx == 0:
                        clustered = pd.DataFrame(data[i])
                    else:
                        df_to_append = pd.DataFrame(data[i])
                        clustered = pd.concat([clustered, df_to_append], axis=1)
                
                # plot:        
                plt.figure(figsize=compact)
                clust_CM = clustered.corr()
                # seaborn.heatmap(round(clust_CM,2), cmap='RdBu', annot=True, annot_kws={"size": 7}, vmin=-1, vmax=1);
                seaborn.heatmap(clust_CM, cmap=cmap, annot=False, vmin=-1, vmax=1,
                                xticklabels=True, yticklabels=True)
                plt.savefig(output_name + '_Cs' + Cs_tag + '_thr' + str(threshold) + '_cmat.svg', dpi = 1000, bbox_inches='tight')
            
    # cheeky split correlation matrix (comparing cluster 0 and all here, each in one triangle):
    # plot correlation matrix:
    plt.figure(figsize=compact)
    ax1 = seaborn.heatmap(CML, annot=False, cmap=cmap, fmt='.2f', linewidths=0.5, vmin = -1, vmax = 1,
                         xticklabels=True, yticklabels=True,
                         square=True,
                         mask= np.triu(np.ones_like(CML, dtype=bool), k=1), # to just show triangle!!
                         cbar_kws={'orientation': 'horizontal',
                                   'location': 'top',
                                   'pad': 0.02,})
    cbar = ax1.collections[0].colorbar
    cbar.ax.tick_params(pad=1)
    cbar.set_label('correlation', labelpad=2)
    ax2 = seaborn.heatmap(CMU, annot=False, cmap=cmap, fmt='.2f', linewidths=0.5, vmin = -1, vmax = 1,
                         xticklabels=True, yticklabels=True,
                         square=True,
                         mask= np.tril(np.ones_like(CMU, dtype=bool), k=0),
                         cbar = False)
    LT_tag = ''.join([str(x) + ',' for x in CML_clusters])[:-1]
    UT_tag = ''.join([str(x) + ',' for x in CMU_clusters])[:-1]
    plt.savefig(output_name + '_C' + LT_tag + 'LT_' + UT_tag + 'UT_mat.svg', dpi = 1000, bbox_inches='tight')    
    
    
# %%
# popularity of different processes:
# CURRENTLY compare UP TO 5 most popular clusters (slicing capped by number of clusters)
if True:
    labels_champ = [x.replace('S1','S') for x in labels_latex]
    for i in range(len(labels_champ)):
        labels_champ[i] = labels_champ[i].replace(',', ' ')#'$\\leftrightarrow$')
        for j in range(10):
            labels_champ[i] = labels_champ[i].replace('V' + str(j), 'V' + '$_' + str(j) + '$')

    cluster_choices = clusters_by_pop_desc[0:5]
    # cluster_choices = [2,3,4] # for LN D=1
    # formatting - must have options for at least each cluster choice, can be longer:
    
    heights = [0.8, 0.65, 0.40, 0.25, 0.1] # ideally descending
    alphas = [0.3, 0.3, 0.5, 0.7, 1] # ideally ascending or same
    pops_all = [sum([True for point in points if abs(point[p]) > 0])/len(points)
                for p in range(len(labels))]
    plt.figure(figsize=single_col_tall_figsize)
    plt.barh(range(len(labels)), pops_all,
            edgecolor = 'black', color = 'none', alpha = 0.5, height = 1, label = 'all clusters')
    for i, cluster_choice in enumerate(cluster_choices):
        pops_choice = [sum([True for point in models_by_clusters[cluster_choice] if abs(point[p]) > 0])/len(models_by_clusters[cluster_choice])
                   for p in range(len(labels))]
        plt.barh(range(len(labels)), pops_choice,
                color = colours[i], alpha = alphas[i], height = heights[i], label = 'cluster ' + str(cluster_choice))
    plt.xlabel('presence')
    #plt.ylabel('parameter')
    plt.yticks(range(len(labels)), labels_champ)
    plt.legend()
    plt.savefig(output_name + '_process_popularity' + '.svg', 
                dpi = 1000, bbox_inches='tight')

        
        
#%%        
# sample subset of models from each of cluster choices, evaluate dynamics, find mean and standard deviation:

# want for each observable numpy array
# dyynamics produces array in time
# stack multiple models vertically
# then can do mean, std over columns
# plot this vs target

if True:
    # section settings:
    cluster_choices = list(range(chosen_k)) # note: now taken from above section, enable if required separately
    samples = 1000
    
    # target data:
    # note: datasets and observable labels must be encapsulated into lists
    with open(target_data_pickle_file,
              'rb') as filestream:
        simulated_data = pickle.load(filestream)    
    ts, sx, sy, sz = [simulated_data[x] for x in ['ts', 'sx', 'sy', 'sz']]
    measurement_datasets = [sx, sy, sz]
    measurement_observables = ['sigmax', 'sigmay', 'sigmaz']
    evaluation_observables = ['sigmax', 'sigmay']
    
    # cumulative evaluated arrays combining all chosen clusters,
    # also means and stds now as dictionaries storing this for each chosen cluster for overlaying:
    cumul_evaluated_arrays = {}
    means = {}
    stds = {}
    
    # turn each parameters vector into model and evaluate and save observables:
    samples_per_cluster = []
    for j, chosen_cluster in enumerate(cluster_choices):
        model_set = models_by_clusters[chosen_cluster]
        vectors = random.sample(model_set, samples_this_cluster := min(samples, len(model_set)))
        samples_per_cluster.append(samples_this_cluster)
        evaluation_ts = ts
        evaluated_datasets = {obs: [] for obs in evaluation_observables} 
        model = learning_model.LearningModel()
        for vector in vectors:
            model.configure_to_params_vector((vector, labels, labels_latex),
                                              D = D,  
                                              qubit_initial_state = ops['plus'],
                                              defect_initial_state = ops['mm'])
            temp = model.calculate_dynamics(evaluation_ts, evaluation_observables)
            for i in range(len(evaluation_observables)):
                evaluated_datasets[evaluation_observables[i]].append(temp[i])
            
        # stack sample models evaluated data:
        # entry for each observable is array, each row for one model,
        # each column for one evaluation time, to find mean and std along columns     
        evaluated_arrays = {obs: np.stack(evaluated_datasets[obs])
                            for obs in evaluation_observables}
        
        means[chosen_cluster] = {obs: evaluated_arrays[obs].mean(axis=0)
                  for obs in evaluation_observables}
        
        stds[chosen_cluster] = {obs: evaluated_arrays[obs].std(axis=0)
                  for obs in evaluation_observables}
        
        if not True: # individual plots for each cluster
            for i, op in enumerate(evaluation_observables):
                plt.figure(figsize=single_col_figsize)
                plt.xlabel(r't ($\mu s$)')
                plt.ylabel(ops_longlabels[op])
                plt.ylim([-1, 1])
                plt.plot(evaluation_ts, means[chosen_cluster][op], 'r-', linewidth = 0.7, alpha = 0.7)
                plt.fill_between(evaluation_ts, means[chosen_cluster][op]-stds[chosen_cluster][op], means[chosen_cluster][op]+stds[chosen_cluster][op],
                                  alpha=0.3, color='tomato', label = 'cluster ' + str(chosen_cluster))
                plt.errorbar(ts, measurement_datasets[i], yerr = noise_stdev,
                              fmt = 'b.', ecolor = 'b', markersize = 1, label = 'target', alpha = 1, linewidth = 0.5)
                plt.legend()
                plt.savefig(output_name + '_C' + str(chosen_cluster)
                            + '_samp' + str(min(samples, len(model_set)))
                            + '_' + op + '_solo.svg', dpi = 1000, bbox_inches='tight')
             
            
        # also add to cumulative array:
        for obs in evaluation_observables:
            if j == 0: # ie. first iteration
                cumul_evaluated_arrays[obs] = evaluated_arrays[obs]
            elif j > 0:
                cumul_evaluated_arrays[obs] = np.concatenate((cumul_evaluated_arrays[obs], evaluated_arrays[obs]), axis = 0)
                
    # calculate cumulative dynamics (samples from all clusters, weighted by cluster popularity)
    key = tuple(range(chosen_k)) # all clusterrs together
    
    weights = [clusters_popularity[j] for j in range(chosen_k) for i in range(samples_per_cluster[j])]
    # means[key] = {obs: cumul_evaluated_arrays[obs].mean(axis=0)
    #          for obs in evaluation_observables}
    means[key] = {obs: np.average(cumul_evaluated_arrays[obs], axis=0, weights=weights)
              for obs in evaluation_observables}
    # stds[key] = {obs: cumul_evaluated_arrays[obs].std(axis=0)
    #          for obs in evaluation_observables}
    stds[key] = {obs: np.sqrt(np.average((cumul_evaluated_arrays[obs] - means[key][obs])**2, axis=0, weights=weights))
              for obs in evaluation_observables}
    
#%%    
# plot dynamics sweep of all chosen clusters combined, and all chosen clusters separate dynamics overlay 
if True:
    # !!! CAREFUL!! this has not yet been updated with weights for just specific clusters selection
    
    cluster_choices = key
    if False: cluster_choices = [4,5] # only showing dynamics of handpicked clusters
    clusters_label = 'clusters ' + ''.join([str(x) + ', ' for x in cluster_choices])[:-2]
    clusters_label_short = ''.join([str(x) + ',' for x in cluster_choices])[:-1]

    
    
    curveLW = 0.75
    ebarLW = 0.35
    errorbarformatting = {'linestyle': '', 
                          'linewidth': 0, # this would connect the points - not wanted
                          'ecolor': 'k', 'elinewidth': ebarLW, 'capsize': 0.35, 'capthick': ebarLW,
                          'marker': 'D' , 'mfc': 'k', 'mec': 'none', 'mew': ebarLW, 'markersize': 1.0, 
                          'alpha': 0.5,
                          'label': 'target'
                          }
    
    for i, op in enumerate(evaluation_observables):
        
        # plot cumulative means and stds (combining all chosen clusters):
        key = tuple(cluster_choices)
        plt.figure(figsize=single_col_figsize)
        plt.xlabel(r't ($\mu s$)')
        plt.ylabel(ops_longlabels[op])
        plt.ylim([-0.2, 0.8])
        plt.plot(evaluation_ts, means[key][op], 'r-', linewidth = curveLW, alpha = 0.75)
        plt.fill_between(evaluation_ts, means[key][op]-stds[key][op], means[key][op]+stds[key][op],
                         alpha=0.2, facecolor='tomato', edgecolor = 'none', label = clusters_label)
        plt.errorbar(ts, measurement_datasets[i], yerr = noise_stdev,
                     **errorbarformatting
                     )
        #plt.legend()
        plt.savefig(output_name + '_Cs' + clusters_label_short
                    + '_samp' + str(min(samples, len(model_set)))
                    + '_' + op + '_lump_adhoc.svg', dpi = 1000, bbox_inches='tight')
    
    
        # plot together means with stds filling for different clusters (overlay)
        # note: maybe manually specify list of colours
        plt.figure(figsize=single_col_figsize)
        plt.xlabel(r't ($\mu s$)')
        plt.ylabel(ops_longlabels[op])
        plt.ylim([-0.2, 0.8])
        for j, key in enumerate(cluster_choices): 
            plt.plot(evaluation_ts, means[key][op], '-', linewidth = curveLW, alpha = 0.75, color = colours[j])
            plt.fill_between(evaluation_ts, means[key][op]-stds[key][op], means[key][op]+stds[key][op],
                             alpha=0.1, label = '' + str(key), facecolor = colours[j], edgecolor = 'none')
        plt.errorbar(ts, measurement_datasets[i], yerr = noise_stdev,
                     **errorbarformatting
                     )
        plt.legend(ncol = 2)
        plt.savefig(output_name + '_Cs' + clusters_label_short
                    + '_samp' + str(min(samples, len(model_set)))
                    + '_' + op + '_overlay_adhoc.svg', dpi = 1000, bbox_inches='tight')



#%%
# also plot champion parameter vectors for chosen clusters:
if True:
    champions = {}
    #champ_posteriors = {}

    for c in cluster_choices:
    
        # find highest posterior and corresponding parameter vector (point) for each cluster assignment c
        champion, posterior, assignment = max(filter(lambda x: x[2] == c, zip(points, posteriors, assignments)),
                                            key = lambda x: x[1])
        champions[assignment] = champion
        #champ_posteriors[assignment] = posterior
        #vectorised_champion = (champion, labels, labels_latex)
        
    champions_array = np.stack([champions[x] for x in cluster_choices])
    
    labels_champ = [x.replace('S1','S') for x in labels_latex]
    for i in range(len(labels_champ)):
        labels_champ[i] = labels_champ[i].replace(',', ' ')#'$\\leftrightarrow$')
        for j in range(10):
            labels_champ[i] = labels_champ[i].replace('V' + str(j), 'V' + '$_' + str(j) + '$')
    
    #%%
    champ_figsize = (2, 3)
    plt.figure(figsize=champ_figsize)
    axisfontsize = fontsize
    img = plt.imshow(np.transpose(champions_array), interpolation='none', aspect='0.5')
    cbar = plt.colorbar(img, fraction=0.015, location='top', pad=0.015) # , cmap='viridis' ???? not doing anything?
    plt.set_cmap('viridis')
    cbar.ax.tick_params(labelsize=fontsize)
    cbar.set_label('(' + unit + ')', labelpad = 3)
    plt.xticks(ticks = [x for x in range(champions_array.shape[0])], labels = [x for x in range(champions_array.shape[0])])
    #plt.ylabel('parameter', fontsize=axisfontsize)
    plt.yticks(range(len(labels_latex)), labels = labels_champ)
    plt.xlabel('cluster', fontsize=axisfontsize)
    plt.gca().tick_params(axis='both', which='major')
    plt.savefig(output_name + '_champions_k' + str(chosen_k) + '.svg',  dpi = 1000, bbox_inches='tight')
    plt.savefig(output_name + '_champions_k' + str(chosen_k) + '.pdf',  dpi = 1000, bbox_inches='tight')

    

#%%
# histogram of chosen parameter values as a marginal of posterior distrubution (pdf)
if False:
    points_array = np.stack(points) # columns for each parameter so that this[:, j] are j-th parameter values
    
    for j in range(20):
        vals = points_array[:, j]
        if True: 
            # remove zeros:
            vals_onlynonzero = vals[vals != 0]
        param_label = labels_latex[j]
        filename_label = labels[j]
        plt.figure(figsize=single_col_figsize)
        #bins = 10 ** np.linspace(min(vals), max(vals), 100)
        if False:
            plt.hist(vals, alpha = 0.7, color = 'turquoise'
                     ,bins = 100, label = 'all'
                     )
        plt.hist(vals_onlynonzero, alpha = 0.5, color = 'firebrick'
                 ,bins = 400, label = 'non-zero'
                 )
        plt.xlabel(param_label)
        plt.ylim(0,600)
        #plt.xscale('log')
        plt.ylabel('count')
        
        plt.savefig(output_name
                    + '_samp' + str(min(samples, len(model_set)))
                    + '_hist' + filename_label + '.svg', dpi = 1000, bbox_inches='tight')

#%%
# 2D histogram of ad-hoc chosen parameters (marginals now)
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator
if True:
    
    figsize_hist = (1.4,1.4)
    
    
    # points_here = points # all models
    
    # specific clusters
    take_clusters = [1]
    
    points_here = []
    descriptor = ''
    for c in take_clusters:
        points_here.extend(models_by_clusters[c])
        descriptor += str(c) + ','
    if descriptor: descriptor = descriptor[:-1]
    
    points_array = np.stack(points_here) # columns for each parameter so that this[:, j] are j-th parameter values
    
    def dresser(x: str) -> str:
        x = x.replace('S1','S').replace(',', ' ')
        for j in range(10):
            x = x.replace('V' + str(j), 'V' + '$_' + str(j) + '$')
        return x
        
    i, j = 8,9
    vals_first = points_array[:, i]
    param_label_first = dresser(labels_latex[i])
    filename_label_first = labels[i]
    vals_second = points_array[:, j]
    param_label_second = dresser(labels_latex[j])
    filename_label_second = labels[j]
    if False: # can't remove zeros or not same length (no longer coordinates of same vectors)
        vals_first = vals_first[vals_first != 0]
        vals_second = vals_second[vals_second != 0]
    plt.figure(figsize=figsize_hist)
    cs, xs, ys, _ = plt.hist2d(vals_first, vals_second, bins=50, density = False, cmin=1, cmax=100000,
                               norm=LogNorm(), cmap='viridis')
    
    #plt.colorbar(label='count (log)')
    cax = plt.gca().inset_axes([0.90, 0.6, 0.02, 0.3])
    cbar = plt.colorbar(cax=cax)
    cbar.locator = LogLocator(base=10, numticks=3)
    cbar.ax.yaxis.set_ticks_position('left')
    cbar.ax.tick_params(colors='black', labelsize=fontsize)
    cbar.outline.set_edgecolor('black')
    cbar.set_label('counts', color='black', fontsize=fontsize)
    # temp = plt.hist2d(vals_first, vals_second, bins=50, density = False, cmap = 'Purples',
    #                    cmin = 1, cmax = max(temp[0][0])/100)
    
    plt.xlabel(param_label_first + ' (' + unit + ')')
    #plt.ylim(0,600)
    #plt.xscale('log')
    plt.ylabel(param_label_second  + ' (' + unit + ')')
    plt.xlim((0,6)); plt.ylim((0,6)) # 10-8, 15-8
    plt.gca().set_aspect('equal')
    filename_label = filename_label_first + '-' + filename_label_second
    
    plt.savefig(output_name
                #+ '_samp' + str(min(samples, len(model_set)))
                + '_hist' + filename_label + '_Cs' + descriptor + '_adhoc.svg', dpi = 1000, bbox_inches='tight')
    
    # i, j = 2, 4
    # vals_first = points_array[:, i]
    # param_label_first = labels_latex[i]
    # filename_label_first = labels[i]
    # vals_second = points_array[:, j]
    # param_label_second = labels_latex[j]
    # filename_label_second = labels[j]
    # if False: # can't remove zeros or not same length (no longer coordinates of same vectors)
    #     vals_first = vals_first[vals_first != 0]
    #     vals_second = vals_second[vals_second != 0]
    # plt.figure(figsize=single_col_figsize)
    # plt.hist2d(vals_first, vals_second, bins=50, density = True, cmin=0, cmap = 'Purples')
    # plt.xlabel(param_label_first)
    # #plt.ylim(0,600)
    # #plt.xscale('log')
    # plt.ylabel(param_label_second)
    # plt.gca().set_aspect('equal')
    # filename_label = filename_label_first + '-' + filename_label_second
    
    # plt.savefig(output_name
    #             + '_samp' + str(min(samples, len(model_set)))
    #             + '_hist' + filename_label + '_adhoc.svg', dpi = 1000, bbox_inches='tight')
                              
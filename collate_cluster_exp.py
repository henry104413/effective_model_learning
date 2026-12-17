#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Effective model learning
@author: Henry (henry104413)

For all combinations of Ds and noise_stdevs, collects models from different chains (Rs),
with given subsampling and optional bounds and filtering by annealed status of models,
according to model parameter vectors, or vectorised Liouvillians, as chosen. 
Performs k-means clustering over given range of ks, saves assignments, centres, and metrics
(SSEs and silhouette score) for each k; also outputs metrics as a function of k.

Also saves collated subsampled models used for clustering in form of points 
(parameter vectors, or optionally vectorised Liouvillians),
and associalted tuples of (log likelihood, log prior), both as pickles.
"""

#import sys # for passing command line arguments
#import json
import sklearn.cluster
import sklearn.metrics
import kneed
#import pandas as pd #
import pickle
import configs
#import seaborn #
import matplotlib.pyplot as plt
#import scipy.cluster.hierarchy
#import scipy.spatial.distance
import numpy as np
import time
import itertools
import multiprocessing
#import copy

# global plotting settings:
plt.rcParams.update({'font.size': 6})
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.labelpad'] = 0
plt.rcParams['axes.linewidth'] = 0.25
plt.rcParams['xtick.major.width'] = 0.25
plt.rcParams['ytick.major.width'] = 0.25
single_col_figsize=(3.41,2)
single_col_tall_figsize=(3.41,4)
single_col_square_figsize=(3.41,3.41)

target_files = ["Wit-Fig4-5-0_1", "Wit-Fig4-6-0_025", "Wit-Fig4-6-0_1", "Wit-Fig4-6-0_2", "Wit-Fig4-7-0_1"]
target_files = ["Wit-Fig4-6-0_025"]
defects_counts = [2]#,2,3]
repetition_numbers = [10] # only works if same Rs for each, otherwise have to specify and zip
FDRs = list(itertools.product(target_files, defects_counts, repetition_numbers))

#%%


def execute_clustering(run_configs: tuple) -> None:
    """
    Run clustering for each configuration tuple (here source file, D, and number of Rs done for this file-D config) 
    Arguments: (target_file, defects_count, repetitions_number) or (target_file, D, Rs)
    """
    target_file, defects_count, repetitions_number = run_configs

    #%%
    # settings and source data:
    experiment_name_base = '261217-quicktest1'
    og_source = '_' + target_file # in naming convention referencing original data used to create simulated data 
    config_name = 'Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-'
    noise_stdevs = [0]
    Ds = [defects_count]# this way assuming single D as different Ds would be launched via multiprocessing
    Rs = [i for i in range(repetitions_number)]#[1,2,3] # for combining chains - same for all Ds above
    if False: Rs_tag = ''.join([x + ',' for x in map(str, Rs)])[:-1] # lists all Rs - may crash if file name too long
    if len(Rs)>1: Rs_tag = str(Rs[0]) + 'thru' + str(Rs[-1]) 
    else: Rs_tag = str(Rs[0])
    min_clusters = 2
    max_clusters = 10
    bounds = []
    verbosity = 0
    burn = 0
    subsample = 1000 # take every however-many-eth point; 1 means every point taken
    only_saving_freshly_accepted = False # generally false as current proposal repeated in chain when new proposal rejected
    # note: needs to be set correctly for other lists lengths (likelihood etc) to match proposal lists lengths
    only_take_annealed = False
    # note: if no annealing was done (flag would have been false), this automatically takes all even if set to true
    vectorisation = 'parameters'
    model_objects_switch = False # switch for importing full models - no longer done 
    
    # note: assumings all Rs for each D and all Ds for each noise_stdev
    
    # go over all combinations of noise_stdevs and Ds:
    if not noise_stdevs: noise_stdevs = [False]
    for noise_stdev in noise_stdevs:
        experiment_name = experiment_name_base
        if type(noise_stdev) in [int, float]:
            experiment_name += '_std' + str(noise_stdev).replace('.','p')
        experiment_name += og_source
        for D in Ds:
            
            # output name:
            output_name = experiment_name + '_' + config_name + '_D' + str(D) + '_Rs' + Rs_tag + '_e' + str(subsample)
             
            # container for points to cluster (vectorised and decomplexified Liouvillians, or parameter vectors),
            # as well as corresponding log likelihood-prior pairs
            points = []
            log_likelihoods_priors = []
            
            # time trackers for profiling:
            new_time = time.time()
            time_last = new_time
            
            # number subsampled clustered models taken from each chain:
            taken_from_each_R_subsampled = []
            
            labels_obtained = False
            for R in Rs:
                
                
                # import accepted proposals and step-related quantities from chain output dictionary:
                filename = experiment_name + '_' + config_name + '_D' + str(D) + '_R' + str(R)
                with open(filename + '_proposals.pickle',
                          'rb') as filestream:
                    proposals = pickle.load(filestream)
                    # note: this is used inside function scopes below as a global variable 
                    # - parser may show error but works fine in Python 3.11
                
                # filters for proposals inclusion:
                def annealing_steps_filter(): 
                    # generator returning true if corresponding step was annealed,
                    # or if no annealing took place (ie. shock_anneal_at set to False)
                    # note: used in zip together with sequences of length of acceptance list (ie. maximum steps) 
                    if 'annealed' in proposals and only_take_annealed:
                        return (x for x in proposals['annealed'])  
                    elif 'shock_anneal_at' in proposals and only_take_annealed:
                        return (i > proposals['shock_anneal_at'] for i in range(len(proposals['acceptance'])))
                    else: # ie. treat all as allowed by annealing filter
                        return (True for x in proposals['acceptance'])
                def postburn_steps_filter(burn: int = 0):
                    # generator returning true if corresponding step came after burn-in
                    # note: used in zip together with sequences of length of acceptance list (ie. maximum steps) 
                    return (i >= burn for i in range(len(proposals['acceptance'])))
                def accepted_proposals_to_include_filter():
                    # generator returning true if corresponding proposal was after burn-in,
                    # and was annealed or annealing switched off or not taking only annealed,
                    # acceptance checked if only fresh accepted proposals were being saved (default is to repeat when rejected)
                    # note: used in zip together with sequences of length of only accepted proposals list
                    return ((x and y) for (x, y, z) in 
                            zip(annealing_steps_filter(), postburn_steps_filter(burn), proposals['acceptance'])
                            if (z or not only_saving_freshly_accepted))
                
                # select filtered proposals:
                if (model_objects_used := (model_objects_switch and ('proposals' in proposals))):
                    # ie. using model objects here
                    accepted_proposals = [x for (x,y) in zip(proposals['proposals'], accepted_proposals_to_include_filter())
                                          if y]
                else: accepted_proposals = False
                accepted_vectors = [x for (x,y) in zip(proposals['vectors'], accepted_proposals_to_include_filter())
                                      if y]
                accepted_log_likelihoods_priors = [w for (w,x,y,z) 
                                                   in zip(proposals['log_likelihood_prior'], proposals['acceptance'],
                                                          annealing_steps_filter(), postburn_steps_filter(burn))
                                                   if (x or not only_saving_freshly_accepted) and y and z]
                
                # !!! note: only accepted proposals and vectors are saved in proposals, 
                # whereas other step-related entries in proposals dictionary are for all proposals regardless of acceptance
                
                # set parameter labels:
                if not labels_obtained:
                    def load_best():
                        try:
                            with open(filename + '_best.pickle', 'rb') as filestream:
                                best = pickle.load(filestream)
                            return True, best
                        except:
                            return False, None
                    if model_objects_switch: 
                    # take parameter labels off of 1st proposal model object if loaded:
                        hyperparams = configs.get_hyperparams(config_name)
                        _, labels, labels_latex = (
                            accepted_proposals[0].vectorise_under_library(hyperparameters = hyperparams))
                    elif 'params_labels_latex' in proposals and 'params_labels' in proposals:
                    # take directly from proposals dictionary if stored:
                        labels, labels_latex = (
                            proposals['params_labels'], proposals['params_labels_latex'])
                    elif (temp := load_best())[0]:
                    # try and take from best if loaded succesfully;
                    # note: temp is tuple of (success flag of loading best, best model, hyperparams)
                        hyperparams = configs.get_hyperparams(config_name)
                        _, best = temp
                        _, labels, labels_latex = (
                            best.vectorise_under_library(hyperparameters = hyperparams))
                    else:
                        # if not obtained otherwise, just use parameter numbers as labels:
                        print('Could not obtain parameters labels - using numerals instead', flush = True)
                        labels = [str(x) for x in range(len(accepted_vectors[0]))]
                        labels_latex = [str(x) for x in range(len(accepted_vectors[0]))]
                    labels_obtained = True
                
                
                # collect all points including log likelihood-prior pairs:
                
                # split into segments determined by bounds:    
                if len(bounds) > 1: # plot chain segments determined by bounds:
                    indices = list(range(len(accepted_log_likelihoods_priors)))
                    plt.figure(figsize=single_col_figsize)
                    plt.plot(indices, log_likelihoods := [x[0] for x in accepted_log_likelihoods_priors], '-', c = 'orange', linewidth = 0.5)
                    plt.yscale('log')
                    ymin = min(log_likelihoods)
                    ymax = max(log_likelihoods)
                    plt.ylabel('log likelihoods')
                    plt.xlabel('accepted model')
                    for region in bounds:
                        plt.plot([region[0], region[0]], [ymin, ymax], 'r-', linewidth = 1)
                        plt.plot([region[1], region[1]], [ymin, ymax], 'g-', linewidth = 1)
                    plt.savefig(output_name + '_chain_segments.svg')
                    plt.clf()
                    
                # take only points between the specified regions (sets of bounds),
                # also corresponding log likelihood-prior pairs:
                if bounds:
                    working_proposals = []
                    working_vectors = []
                    working_log_likelihoods_priors = []
                    for region in bounds:
                        if model_objects_used:
                            working_proposals.extend(accepted_proposals[region[0]:region[1]])
                        working_vectors.extend(accepted_vectors[region[0]:region[1]])
                        working_log_likelihoods_priors.extend(accepted_log_likelihoods_priors[region[0]:region[1]])
                else:
                    working_proposals = accepted_proposals
                    working_vectors = accepted_vectors
                    working_log_likelihoods_priors = accepted_log_likelihoods_priors
                    
                # turn proposals into points for clustering as per vectorisation choice:
                new_points = []
                if vectorisation == 'Liouvillian': # use Liouvillian
                    for new_model in working_proposals:
                        # build Liouvillian, turn into 1D vector, separate real and imaginary parts and concatenate:
                        # note: scikit-learn cannot work with complex vectors
                        Liouvillian_mat = new_model.build_Liouvillian()
                        Liouvillian_vect_complex = Liouvillian_mat.ravel()
                        Liouvillian_vect_separated = np.concatenate((Liouvillian_vect_complex.real, Liouvillian_vect_complex.imag))
                        new_points.append(Liouvillian_vect_separated)
                elif vectorisation == 'parameters': # use model vector
                    if False: 
                    # now vectors are saved by chain and imported so this is redundant
                    # retained here for legacy reasons
                        for new_model in working_proposals:
                            new_points.append(new_model.vectorise_under_library(hyperparameters = hyperparams)[0])
                    else:
                        new_points = working_vectors
                
                # append points for this R with subsampling as specified (reducing requirements):
                taken_from_each_R_subsampled.append(len(working_log_likelihoods_priors[0::subsample]))
                points.extend(new_points[0::subsample])
                log_likelihoods_priors.extend(working_log_likelihoods_priors[0::subsample])
                
                
            # final array to feed into clusterer 
            # note: each row a different model:
            points_array = np.stack(points)
            #points_array = points_array[0::subsample,:] # if sampling subsampling combined chains, not now - changes edge cases!
            
            # also export lists of points and log likelihood-prior pairs:
            with open(output_name + '_points.pickle', 'wb') as filestream:
                pickle.dump(points, filestream)
            with open(output_name + '_log_likelihoods_priors.pickle', 'wb') as filestream:
                pickle.dump(log_likelihoods_priors, filestream)
            
            print('\n.....\ndata preparation time pre-clustering (s):' 
                  + str(np.round((new_time := time.time()) - time_last,2)) + '\n.....\n', flush = True)
              
            
            #%% clustering execution:
            
            clusters_counts = list(range(min_clusters, max_clusters + 1))
            
            # containers for clustering outputs:
            SSEs = []
            centres = []
            assignments = []
            iters_required = []
            silhouette_scores = [] # higher is better
            
            # go over all cluster numbers:
            time_last = time.time()
            outputs_each_k = {}
            for k in clusters_counts:
            
                # perform k-means clustering:
                kmeans = sklearn.cluster.KMeans(
                    init = "random", # "random" or "k-means++"
                    n_clusters = k, # number of clusters
                    n_init = 10, # number of random initialisations
                    max_iter = 30, # maximum centroid adjustments 
                    # note: usually converges in just a handful of iterations
                    random_state = None # just leave this
                    , verbose = verbosity
                    )
                kmeans.fit(points_array)
                
                # save outputs for latest k:
                # note: rewritten when looping over multiple k's
                SSEs.append(kmeans.inertia_)
                centres.append(kmeans.cluster_centers_)
                assignments.append(kmeans.labels_)
                iters_required.append(kmeans.n_iter_)
                if k >= 2:
                    silhouette_scores.append(sklearn.metrics.silhouette_score(points_array, kmeans.labels_))
                else: silhouette_scores.append(np.nan)
                
                # save outputs for this k:
                outputs_each_k[k] = {}    
                outputs_each_k[k]['SSEs'] = kmeans.inertia_
                outputs_each_k[k]['centres'] = kmeans.cluster_centers_
                outputs_each_k[k]['assignments'] = kmeans.labels_
                outputs_each_k[k]['iters_required'] = kmeans.n_iter_
                if k >= 2:
                    outputs_each_k[k]['silhouette_scores'] = sklearn.metrics.silhouette_score(points_array, kmeans.labels_)
                else: outputs_each_k[k]['silhouette_scores'] = np.nan
            
                # profiling:
                if verbosity > 0 or True:
                    print('\n.....\ndone k = ' + str(k) + '\nthis k time (s):' + str(np.round((new_time := time.time()) - time_last,2)) 
                          + '\n.....\n', flush = True)
                    time_last = new_time
            
            # export dictionary of all outfuts for each k (includes some outputs also saved in other files)
            # variable number of coordinates so variable dimension array as each element of list, hence pickle:
            with open(output_name + '_outputs_each_k.pickle', 'wb') as filestream:
                pickle.dump(outputs_each_k, filestream)
            
            
            
            #%% metrics to find k:
            if max_clusters > min_clusters:
                
                # automatically find knee/elbow aka maximum curvature point:
                knee_finder = kneed.KneeLocator(clusters_counts,
                                                SSEs,
                                                curve="convex",
                                                direction="decreasing"
                                                )
                elbow = knee_finder.elbow
                print('\nElbow found at ' + str(elbow) + ' clusters.\n', flush = True)
                
                # # save dictionary containing successfully imported filenames, explored cluster numbers, 
                # # and list of assignments (in order of filenames) for each explored cluster number:
                # clustering_output = {'filenames': filenames,
                #                      #'clusters_counts': clusters_counts, # already available in keys of assignments
                #                      'assignments': {int(clusters_counts[i]): [int(x) for x in assignments[i]] for i in range(len(clusters_counts))}
                #                      }
                # with open(output_name + '_clustering_output.json', 'w') as filestream:
                #     json.dump(clustering_output,  filestream)
                
                # save SSE and silhouette score vs number of clusters as csv files:
                np.savetxt(output_name + '_clustering_SSEs.csv', 
                           np.transpose([clusters_counts, SSEs]),
                           header = 'clusters,SSEs',
                           delimiter = ',', comments = '')
                np.savetxt(output_name + '_clustering_silhouette_scores.csv', 
                           np.transpose([clusters_counts, silhouette_scores]),
                           header = 'clusters,silhouettes',
                           delimiter = ',', comments = '')
                
                # xlabels for numbers of clusters with just edges (to avoid overlapping when dense)
                x_tick_labels = [clusters_counts[0]] + ['' for x in range(len(clusters_counts)-2)] + [clusters_counts[-1]]
                if not (type(elbow) == type(None)):
                    x_tick_labels[elbow - 
                    clusters_counts[0]] = elbow
                
                # plot and save SSE vs number of clusters:
                plt.figure(tight_layout = True, figsize=single_col_figsize)
                plt.plot(clusters_counts, SSEs, 'b', linewidth = 0.5)
                plt.xlabel('number of clusters')
                plt.ylabel('SSE')
                plt.xticks(ticks = clusters_counts, labels = x_tick_labels)
                plt.title('elbow found at ' + str(elbow))
                plt.savefig(output_name + '_clustering_SSEs.svg',  dpi = 1000, bbox_inches='tight')
                plt.clf()
                
                # plot and save silhouette score vs number of clusters
                plt.figure(tight_layout = True, figsize=single_col_figsize)
                plt.plot(clusters_counts, silhouette_scores, 'r', linewidth = 0.5)
                plt.xlabel('number of clusters')
                plt.ylabel('silhouette score')
                plt.ylim([-0.1,1])
                plt.xticks(clusters_counts, x_tick_labels)
                #plt.title(output_name)
                plt.savefig(output_name + '_clustering_silhouette_scores.svg',  dpi = 1000, bbox_inches='tight')
                plt.clf()
                           
            
            #%% cluster assignments big file:
            
            # save cluster assignment for each point and also cluster centres (latter probably not very useful as it's the Liouvillian coordinates)
            # each for different k, then each column is a different point
            np.savetxt(output_name + '_clustering_assignments.csv',
                       assignments,
                       header = 'assignments',
                       delimiter = ',', comments = '')
            # variable number of coordinates so variable dimension array as each element of list, hence pickle:
            with open(output_name + '_clustering_centres.pickle', 'wb') as filestream:
                pickle.dump(centres, filestream)
                
            print('Finished exporting metrics', flush = True)
            
            
            del proposals # this MAY speed things up before reallocation below - UNTESTED
            
            
            
            #%% collate clustered models:
            # create dictionary where keys are cluster labels,
            # and entries are lists of all parameter vectors for that cluster;
            # whole dictionary specific to k - use elbow for now 
            
            # go over selected ks:
            ks = clusters_counts
            for k in ks:
                
                # make dictionary where keys are cluster labels and entries all points (parameter vectors) in that cluster:
                points_by_clusters = {}
                for label in set(outputs_each_k[k]['assignments']): # label (number) for each cluster
                    points_by_clusters[label] = [x for (x,y) in zip(points, outputs_each_k[k]['assignments'])
                                                 if y == label]
                
                # save as pickle:
                with open(output_name + '_k' + str(k) + '_combined_assignments.pickle', 'wb') as filestream:
                    pickle.dump(points_by_clusters, filestream)
                
            
                
            #%% plot assignments and centres given for specified ks
            # DEPRECATED and not up to date
            # - if needed requires updating with vectors instead of model objects!
            # and requires new filter generators!!!
            
            if False:
                
                ks = clusters_counts # ks to save assignment and centres for - can be cluster_counts, [elbow], or other
                # ks = [elbow]
                
                for k in ks:
                
                    final_centres = outputs_each_k[k]['centres']
                    final_assignments = outputs_each_k[k]['assignments']
                    # indices in combined list marking where each chain begins:
                    aux = [0] + [sum(taken_from_each_R_subsampled[:i+1]) for i in range(len(taken_from_each_R_subsampled))]
                    
                    
                    # once again get accepted losses to plot against assignment:
                    for i, R in enumerate(Rs):
                    
                        # import accepted loss values and accepted proposals from same output dictionary:
                        # note: already imported earlier for clustering, but not all retained in memory,
                        # hence must be imported again tor these plots
                        filename = experiment_name + '_' + config_name + '_D' + str(D) + '_R' + str(R)
                        with open(filename + '_proposals.pickle',
                                  'rb') as filestream:
                            proposals = pickle.load(filestream)
                        accepted_proposals = [x for (x,y) in zip(proposals['proposals'], accepted_annealing_flags)
                                              if (y or not only_take_annealed)]
                        accepted_losses = [x for (x,y,z) in zip(proposals['loss'][1:], proposals['acceptance'], proposals['annealed'])
                                           if y and (z or not only_take_annealed)]
                        
                        # assignment curve (integer values marking pertinent cluster with -1 for burn)
                        overlay = [-1 for x in range(burn)] + [x for x in final_assignments[aux[i]:aux[i+1]]]
                        
                        # subsample also indices and accepted losses for plotting 
                        indices = list(range(len(accepted_losses)))
                        indices_overlay = indices[0::subsample]
                        
                        # plot assignments for this chain
                        fig, ax1 = plt.subplots(tight_layout = True)
                        ax1.plot(indices, accepted_losses, c = 'orange')
                        ax1.set_xlabel('iteration')
                        ax1.set_ylabel('loss', c='orange')
                        ax1.set_yscale('log')
                        ax2 = ax1.twinx()
                        ax2.plot(indices_overlay, overlay, ' ', marker='_', c='blue', alpha = 0.8)
                        ax2.set_ylim([-0.2, k+0.2])
                        ax2.set_ylabel('assignment', c='blue')
                        ax2.set_yticks(list(range(k)))
                        #plt.xticks(clusters_counts, x_tick_labels)
                        #ax1.set_title('assignment to clusters')
                        fig.savefig(output_name + '_R' + str(R) + '_assignment_k' + str(k) + '.svg',  dpi = 1000, bbox_inches='tight')
                        plt.cla()
                        
                        # this is already available for the all-k output saved above so currently disabled
                        if False:
                            np.savetxt(output_name + '_R' + str(R)  + '_assignment_k' + str(k) + '.csv',
                                       overlay,
                                       header = 'assignment',
                                       delimiter = ',', comments = '')
                            
                    # plot and save cluster centres as parameter vectors (rows for each parameter, columns for each cluster):
                    np.savetxt(output_name + '_centres_k' + str(k) + '.csv',
                               final_centres,
                               #header = 'cluster centre parameters vector',
                               delimiter = ',', comments = '')
                    plt.figure(figsize=single_col_figsize)
                    axisfontsize = 6
                    img = plt.imshow(np.transpose(final_centres), interpolation='none', aspect='1')
                    cbar = plt.colorbar(img, fraction=0.015) # , cmap='viridis' ???? not doing anything?
                    plt.set_cmap('viridis')
                    cbar.ax.tick_params(labelsize=6)
                    plt.xticks(ticks = [x for x in range(final_centres.shape[0])], labels = [x for x in range(final_centres.shape[0])])
                    plt.ylabel('parameter', fontsize=axisfontsize)
                    plt.yticks(range(len(labels_latex)), labels = labels_latex)
                    plt.xlabel('cluster', fontsize=axisfontsize)
                    plt.gca().tick_params(axis='both', which='major', labelsize=4)
                    plt.savefig(output_name + '_centres_k' + str(k) + '.svg',  dpi = 1000, bbox_inches='tight')
                    plt.savefig(output_name + '_centres_k' + str(k) + '.png',  dpi = 1000, bbox_inches='tight')
                    plt.clf()
                    # note: viewing the svg in ubuntu's image viewer interpolates between the blocks
                    # - this is not a problem with the file but with the viewer
                    
                    
                    print('Finished potting assignments of consituent models for each chain', flush = True)
                    
if __name__ == '__main__' and True:
        

    with multiprocessing.Pool() as pool:
        
        clustering_outputs = pool.map(execute_clustering, FDRs)



#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Learning Chain instance hyperparameter configuration file.


Usage: Dictionary where keys are names of LearningChain initialiser arguments.

default_chain_hyperparams contains entries for default configuration superseding LearningChain defaults class.

experiment_specific_chain_hyperparams is a dictionary where keys are different experiment names,
and entris are hyperparams dictionaries that overwrite (supersede) given defaults dictionary entries.


@author: Henry (henry104413)
"""
import copy

#couplings_shape_scale = (2, 0.3) - old
#Ls_shape_scale = (2, 0.03) - old
couplings_shape_scale = (1.1, 10)
Ls_shape_scale = (1.02, 4)

default_chain_hyperparams = {    
        'chain_step_options': {
            'tweak all parameters': 36,
            'add qubit L': 1,
            'remove qubit L': 1,
            'add defect L': 1,
            'remove defect L': 1,
            'add qubit-defect coupling': 1, 
            'remove qubit-defect coupling': 1,
            'add defect-defect coupling': 1, 
            'remove defect-defect coupling': 1
            },
        
        'temperature_proposal': (2.1, 0.001), # either value or (shape, scale) of gamma to sample
        
        'complexity_factor': 10, 
        # note: expected number of processes akin to STD in dynamics - creates natural posterior scale
        
        'shock_anneal_at': False, # iteration to perform switch to annealed regime
        # note: currently annealing only parameters handler
        
        'fix_tweak_width_at': 1000000, # iteration to fix tweak widths after adaptation
        # if false or set to zero, no adaptation will take place, same as if adaptation factor False or number 1
        
        'start_tweak_width_adaptation_at': 10000, # earliest iteration to start tweak width adaptation
        
        'fix_temperature_at': False, # iteration to fix tweak widths after adaptation
        # if false or set to zero, no adaptation will take place, same as if adaptation factor False or number 1
        
        'start_temperature_adaptation_at': False, # earliest iteration to start tweak width adaptation
        
        'tweak_width_annealing_factor': 0.1, # to scale tweak widths for all parameter classes when annealing
        
        # window, target acceptance rate, and scaling for adaptive tweak width tuning:
        # note: currently window covers all step types, but rate taken from only tweak steps (open to changing)
        'acc_window': 1000,
        'tweak_width_adaptation_factor': 5, # probably 5 is optimal
        'temperature_adaptation_factor': 1, # now say 2?
        'acc_rate_max': 0.5,
        'acc_rate_min': 0.1,
        'tweak_width_adaptation_factor_rescaling': 0.995, 
        
        
        'params_handler_hyperparams': { 
            'initial_tweak_widths': {'couplings' : 0.05, #0.4,
                                     'energies' : 0.005, #0.04,
                                     'Ls' : 0.005 #0.04
                                     },
            'annealed_tweak_widths': {'couplings' : 0.04, #0.04,
                                      'energies' : 0.004, #0.004,
                                      'Ls' : 0.004 #0.004
                                      }
            
            },
        
        'qubit_Ls_library': { # sampled from mirrored gamma distribution with given (shape, scale)
           'sigmax': Ls_shape_scale
           ,'sigmay': Ls_shape_scale
           ,'sigmaz': Ls_shape_scale
           },
     
        'defect_Ls_library': { # sampled from mirrored gamma distribution with given (shape, scale)
           'sigmax': Ls_shape_scale
           ,'sigmay': Ls_shape_scale
           ,'sigmaz': Ls_shape_scale
           },
     
        'qubit2defect_couplings_library': { # sampled from mirrored gamma distribution with given (shape, scale)
           (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
           },
        
        'defect2defect_couplings_library': { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },
        
        'params_thresholds': { # minimum values for parameters - if below then process dropped
            # currently discontinued - sampling from distributions not heavy around zero seems to dispense with need
            # also priors introduced decaying at zero and +inf                
            'Ls':  1e-7,
            'couplings': 1e-6
            },
        
        'params_priors': { # (shape, scale) for gamma dristributions each for one parameter class
            'couplings': (1.1, 10),
            'energies': (1.1, 10),   
            'Ls': (1.02, 4)
            },
        
        'params_bounds': { # (lower, upper) bounds when using rejection sampling - False means no rejection sampling to take place
            'couplings': (0.1, 10),
            'energies': (0.01, 1),   
            'Ls': (0.01, 0.1)
            },
        
        'custom_function_on_dynamics_return': False, #custom_func
        
        'iterations_till_progress_update': 1000
}        
        


specific_experiment_chain_hyperparams = {
# 0)  
'Lsyst-sz-Lvirt--Cs2v-sx-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
         #'sigmax': Ls_shape_scale
         #,'sigmay': Ls_shape_scale
         'sigmaz': Ls_shape_scale
         },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
         #'sigmax': Ls_shape_scale
         #,'sigmay': Ls_shape_scale
         #,'sigmaz': Ls_shape_scale
         },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
         (('sigmax', 'sigmax'),): couplings_shape_scale
         #,(('sigmay', 'sigmay'),): couplings_shape_scale
         #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
         },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
         #(('sigmax', 'sigmax'),): couplings_shape_scale
         #,(('sigmay', 'sigmay'),): couplings_shape_scale
         #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
         }
    },

# 1)    
'Lsyst-sz-Lvirt--Cs2v-sx-Cv2v-sx-':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
 
 # 2)   
'Lsyst-sx,sy,sz-Lvirt--Cs2v-sx-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 3)    
'Lsyst-sx,sy,sz-Lvirt--Cs2v-sx-Cv2v-sx-':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
 
 # 4)   
'Lsyst-sx,sy,sz-Lvirt-sx,sy,sz-Cs2v-sx-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
 
 # 5)   
'Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx-Cv2v-sx-':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
 
 # 6)   
'Lsyst-sz-Lvirt--Cs2v-sx,sy,sz-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 7)    
'Lsyst-sz-Lvirt--Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 8)    
'Lsyst-sx,sy,sz-Lvirt--Cs2v-sx,sy,sz-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 9)    
'Lsyst-sx,sy,sz-Lvirt--Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 10)    
'Lsyst-sx,sy,sz-Lvirt-sx,sy,sz-Cs2v-sx,sy,sz-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
 
 # 11)   EVERYTHING
'Lsyst-sx,sy,sz-Lvirt-sz,sy,sz-Cs2v-sx,sy,sz-Cv2v-sx,sy,sz-':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          ,'sigmay': Ls_shape_scale
          ,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 12)    
'Lsyst-sx-Lvirt--Cs2v-sx-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 13)    
'Lsyst-sx-Lvirt--Cs2v-sz-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          (('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 14)    
'Lsyst-sz-Lvirt--Cs2v-sz-Cv2v--':
    {
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          (('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
    
# 15)
'Lsyst-sz-Lvirt--Cs2v-sx,sy-Cv2v--':
{
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          #(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },

# 16)
'Lsyst-sz-Lvirt--Cs2v-sx,sz-Cv2v--':
{
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #(('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    },
    	
# 17)               
'Lsyst-sz-Lvirt--Cs2v-sx-Cv2v-sx,sy,sz-': # couplings between virtuals instead of sys-virt?
{
    'qubit_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          'sigmaz': Ls_shape_scale
          },

    'defect_Ls_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          #'sigmax': Ls_shape_scale
          #,'sigmay': Ls_shape_scale
          #,'sigmaz': Ls_shape_scale
          },

    'qubit2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          #,(('sigmay', 'sigmay'),): couplings_shape_scale
          #,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          },

    'defect2defect_couplings_library':
        { # sampled from mirrored gamma distribution with given (shape, scale)
          (('sigmax', 'sigmax'),): couplings_shape_scale
          ,(('sigmay', 'sigmay'),): couplings_shape_scale
          ,(('sigmaz', 'sigmaz'),): couplings_shape_scale
          }
    }   
}

    
    
def get_hyperparams(batch_name: str) -> dict:
    """
    Returns dictionary of default hyperparameters
    with inclusion of specific hyperparameters under key given by argument.
    """
    hyperparameters = copy.deepcopy(default_chain_hyperparams)
    hyperparameters.update(specific_experiment_chain_hyperparams[batch_name])
    return hyperparameters

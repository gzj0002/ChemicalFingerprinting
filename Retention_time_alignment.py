# Retention time alignment

#Matlab code cow.m was used for alignment
#Instead of Matlab, Octave packages are used to run the matlab code within python
#Adjust the data window accordingly to accomodate older data
#Source of matlab code - https://ucphchemometrics.com/186-2/algorithms/

# Importing dependencies
import pandas as pd
import numpy as np
import sys
import os
import matplotlib.pyplot as plt
import math
from oct2py import octave


# Subprogram for baseline correction using blank
def baseline_correction(sample,blank):
    
    # Adjusting the shape of array
    if sample.shape[0] > blank.shape[0]:
        sample = sample[:blank.shape[0]]
    else:
        blank = blank[:sample.shape[0]]
    
    # Removing the baseline using a blank
    sample_baseline_corrected = np.subtract(sample,blank)
    
    # Check if the abundance above zero after baseline correction, if below zero, then adjust to zero
    sample_baseline_corrected = np.where(sample_baseline_corrected<0,0,sample_baseline_corrected)
    
    return sample_baseline_corrected

# Importing the target chromatogram
target_df = pd.read_csv('Target.csv',sep=',')
blank_df = pd.read_csv('Blank.csv',sep=',')

# Extracting the time array
target_time = np.array(target_df['RT(minutes) - NOT USED BY IMPORT'])

# Target ions - include the ions as needed
target_ions = [191,217,218]


# Path to the directory containing the chromatogram which needed to be aligned
path_to_all_files = "C:\\Data_raw_DH\\"
files_list = os.listdir(path_to_all_files)

# Eluting time of hopanes and sterane
hopanes_start_time = 19.0
hopanes_end_time = 55.0

steranes_start_time = 19.0
steranes_end_time = 49.0

oil_hopanes_start_time = 17.0
oil_hopanes_end_time = 47.0

oil_steranes_start_time = 17.0
oil_steranes_end_time = 47.0


hopanes_start_time_index = np.argmin(np.abs(target_time-hopanes_start_time))
hopanes_end_time_index = np.argmin(np.abs(target_time-hopanes_end_time))

steranes_start_time_index = np.argmin(np.abs(target_time-steranes_start_time))
steranes_end_time_index = np.argmin(np.abs(target_time-steranes_end_time))

# Aligning (Warping) the chromatogram


# Creating an empty datafram
x_warped_combined = pd.DataFrame()

for i,file in enumerate(files_list):
    if file.endswith('.csv'):

        # Removing the *.csv from the file
        filename_without_extension = file[:-4]

        oil_name = filename_without_extension

        # Splitting the file names - the file name only contains the oil name
        #oil_name = filename_without_extension.split('_')[0]

        # Importing the sample chromatograms into the program
        file_path = os.path.join(path_to_all_files,file)
        unwarped_df = pd.read_csv(file_path,sep=',')

        # Initializing array
        x_warped_all_target_ions = np.array([])

        # Align the extracted ion chromatograms of each sample to the that of the target
        for target_ion in target_ions:
            if oil_name not in old_files_list:
                if target_ion == 191:
                    start_index = hopanes_start_time_index
                    end_index = hopanes_end_time_index
                else:
                    start_index = steranes_start_time_index 
                    end_index = steranes_end_time_index

                # Extracting each target ion's abundance for the total run time
                blank = np.array(blank_df.iloc[start_index:end_index,blank_df.columns.get_loc(str(target_ion))].reset_index(drop=True))
                target = np.array(target_df.iloc[start_index:end_index,target_df.columns.get_loc(str(target_ion))].reset_index(drop=True))            
                x_unwarped = np.array(unwarped_df.iloc[start_index:end_index,unwarped_df.columns.get_loc(str(target_ion))].reset_index(drop=True))

            else:
                time_oil = np.array(unwarped_df['RT(minutes) - NOT USED BY IMPORT'])
                if target_ion == 191:
                    oil_start_index = np.argmin(np.abs(time_oil-oil_hopanes_start_time))
                    oil_end_index = np.argmin(np.abs(time_oil-oil_hopanes_end_time))
                    start_index = hopanes_start_time_index
                    end_index = hopanes_end_time_index

                else:
                    oil_start_index = np.argmin(np.abs(time_oil-oil_steranes_start_time))
                    oil_end_index = np.argmin(np.abs(time_oil-oil_steranes_end_time))
                    start_index = steranes_start_time_index 
                    end_index = steranes_end_time_index

                blank = np.array(blank_df.iloc[start_index:end_index,blank_df.columns.get_loc(str(target_ion))].reset_index(drop=True))
                target = np.array(target_df.iloc[start_index:end_index,target_df.columns.get_loc(str(target_ion))].reset_index(drop=True))            
                x_unwarped = np.array(unwarped_df.iloc[oil_start_index:oil_end_index,unwarped_df.columns.get_loc(str(target_ion))].reset_index(drop=True))            



            # Correcting for baseline 
            target_baseline_corrected = baseline_correction(target,blank) 
            x_unwarped_baseline_corrected = baseline_correction(x_unwarped,blank)

            seg = np.array([43.0])
            slack = np.array([3.0])
            if target_baseline_corrected.shape[0] == x_unwarped_baseline_corrected.shape[0]:
                options = np.array([0, 1, 0, 0, 0])
            else:
                options = np.array([0, 1, 1, 0, 0])

            # Calling the Matlab function Cow.M within python using Octave
            [warping,x_warped_each_target_ion,diagnos] = octave.cow(target_baseline_corrected,x_unwarped_baseline_corrected,seg,slack,options,nout = 3)

            # Resizing the numpy array
            x_warped_each_target_ion = np.array(x_warped_each_target_ion).flatten()

            # Combining warped chromatograms of all ions of each sample into a single numpy array
            x_warped_all_target_ions = np.concatenate((x_warped_all_target_ions,x_warped_each_target_ion))

        # Combining all the aligned extracted ion chromatograms of each sample into a single array
        x_warped_all_target_ions = pd.DataFrame(x_warped_all_target_ions)
        x_warped_all_target_ions.loc[0] = oil_name

    # Combined into a *.csv file
    x_warped_combined = pd.concat([x_warped_combined,x_warped_all_target_ions.T],ignore_index=True)
    if i%20 == 0:
        print(f"Ion: {target_ion}, counter: {i}, filename: {filename_without_extension}, length: {x_warped_all_target_ions.shape[0]}")


# Saving the *.csv file
x_warped_combined.to_csv('x_warped_AllOils_revisedRTWindow.csv',index=False,header=False)
[![GPLv3 License](https://img.shields.io/badge/License-GPL%20v3-yellow.svg)](https://opensource.org/licenses/GPL-3.0)

# FRAP (a [**PyJAMAS**](https://bitbucket.org/rfg_lab/pyjamas/src/master/) plugin)

## Installation
This plugin requires [**PyJAMAS**](https://bitbucket.org/rfg_lab/pyjamas/src/master/) version 2023.12.0 or a more recent one.

Download this repository. Run [**PyJAMAS**](https://bitbucket.org/rfg_lab/pyjamas/src/master/) and select **Plugins**>**Install plugin ...**. Navigate to the location of **frap.py** and select the file. The plugin should be available under the **Plugins** menu.

Alternatively, you  may move the entire folder containing  **frap.py** into the *plugins* folder under the [**PyJAMAS**](https://bitbucket.org/rfg_lab/pyjamas/src/master/) installation that you are using. When you restart [**PyJAMAS**](https://bitbucket.org/rfg_lab/pyjamas/src/master/), the plugin should be available under the **Plugins** menu. 

## Use
Start by annotating the images: you need an annotation file containing the FRAP region of interest (annotated with a polyline) and a second file containing a background region for intensity normalization (also annotated with a polyline): 

annotations_fraproi.pjs                                              | annotations_background.pjs
---------------------------------------------------------------------|------------------------------------------------------------------------
![FRAP annotations](./docs/annotations_fraproi.gif)|![Background annotations](./docs/annotations_background.gif)

You must annotate enough time points for the fluorescence signal in the FRAP region of interest to approach its maximum, asymptotic value. 

Organize your images in as many folders as experimental groups. Within each folder, there should be a subfolder per image containing the image and the corresponding annotations. For example, for the analysis of these three groups:

![Image organization](./docs/image_organization.png)

where **annotations_fraproi.pjs** contains the annotations of the FRAP region of interest, and **annotations_background.pjs** contains the annotations of the background region. These file names can be specified as plugin parameters (see below).

When you run the plugin, a simple user interface appears displaying all the parameters for the plugin and the corresponding values in text format.

![Input dialog](./docs/input_dialog.png)

Modify the parameters as necessary:

**'folders'**:  list with full paths to folders containing data subfolders; there should be one folder in the list for each of the experimental groups.

**'names'**: list containing the experimental group names; theres should be one element per group.

**'roi_annotations_filename'**: the name of the file in each folder that contains the FRAP region of interest annotations.

**'bg_annotations_filename'**: the name of the file in each folder that contains the background region annotations.

**'analyze_flag'**: True if data must be analyzed, False to read previous analysis results.

**'analysis_filename_appendix'**: a string with the appendix to add to the name of the file that stores the analysis results for a given image (the rest of the name will match the annotation file name).

**'save_results'**: True to save results to disk, False otherwise.

**'results_folder'**: path to the folder where the combined analysis results will be stored.

**'t_res'**: temporal resolution in seconds.

**'xy_res'**: spatial resolution in microns.

**'index_time_zero'**: index of the last time point before ablation (e.g. if two images were acquired before ablation, this should be 1).

**'num_slices_fit'**: number of time points after **index_time_zero** to use for fitting the FRAP data to calculate the half-time of FRAP and the mobile fraction. Set to *None* if all available time points should be used.

**'r_min'**: minimum correlation coefficient attained by model fitting to consider a good fit.

**'plot_flag'**: True to generate and display plots, False otherwise.

**'err_style_value'**: select the type of error display in plots: one of 'band' or 'bars'.

**'plot_style_value'**: plot style for box plots (e.g. for half-time or mobile fraction); 'box' for a box-whisker plot, 'violin' for a violin plot.

**'line_width'**: width of the lines in plots in pixels.

Select "Cool!" to proceed with the analysis. The plugin will run through all the selected file groups. The analysis can  be visualized using the Jupyter notebook saved in the *results_folder*:

![Run analysis](./docs/run_analysis.gif)




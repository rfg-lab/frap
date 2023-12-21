import sys
from datetime import datetime
import os
from typing import Dict, List, Optional, Tuple
import warnings

import matplotlib.pyplot as plt
import nbformat as nbf
from nbformat.notebooknode import NotebookNode
import numpy
import pandas as pd
from pandas.core.frame import DataFrame
from PyQt6 import QtCore, QtWidgets
from pandas.core.groupby.groupby import GroupByPlot
from scipy.optimize import leastsq
import seaborn as sns

from pyjamas.pjscore import PyJAMAS
from pyjamas.rplugins.base import PJSPluginABC
from pyjamas.rutils import RUtils


class PJSPlugin(PJSPluginABC):
    BATCH_MEASURE_SCRIPT: str = f"import sys\nsys.path.extend(['{PyJAMAS.folder.rstrip('/pyjamas')}'])\nfrom pyjamas.pjscore import PyJAMAS\na = PyJAMAS()\na.plugin_list[[i for i, aplugin in enumerate(a.plugin_list) if aplugin.name()=='FRAP'][0]].run(parameters)"

    DIRS_BM: List[str] = ['', '']
    ANALYZE_FLAG_BM: bool = True
    ANALYSIS_FILENAME_APPENDIX_BM: str = '_analysis'
    ANALYSIS_EXTENSION_BM: str = '.csv'
    # Save the analysis script in each folder in which an analysis flag is saved.
    SAVE_RESULTS: bool = True
    RESULTS_FOLDER: str = '.'
    SCRIPT_EXTENSION_BM = '.py'
    SCRIPT_FILENAME_APPENDIX_BM: str = '_analysis_script' + PyJAMAS.notebook_extension
    INTENSITY_FLAG_BM: bool = True  # Run intensity section of the analysis/plots?
    IMAGE_EXTENSION_BM: str = '.tif'
    T_RES_BM: float = 4  # Time resolution in seconds.
    XY_RES_BM: float = 16 / (60 * 1.5)  # Spatial resolution in microns.
    INDEX_TIME_ZERO_BM: int = 1  # index = 0 would mean that the last time point before photobleaching is the first one in the movie.
    NUM_SLICES_FIT: Optional[int] = None  # How many time points after photobleaching to use for fitting. None for all available time points.
    R_MIN: float = 0.0  # Minimum correlation to consider fitting results usable.
    PLOT_FLAG_BM: bool = False  # Generate and display plots.
    GROUP_LABELS_BM: List[str] = ['group 1', 'group 2']
    ERR_STYLE_VALUE_BM: str = 'band'  # 'band' or 'bars'
    PLOT_STYLE_VALUE_BM: str = 'box'  # 'box' or 'violin'
    LINE_WIDTH_BM: int = 3

    ROI_FILE_NAME: str = 'annotations_fraproi'  # the roi annotation file name must contain this string (but it could be longer)
    BG_FILE_NAME: str = 'annotations_background'  # the background annotation file name must contain this string (but it could be longer)

    # Read all data and compile into DataFrames.
    COMPILE_DATA_FLAG_BM: bool = True
    NTP_BM: int = 308

    CI_VALUE_BM = 68  # 68% confidence interval can be used to show standard error of the mean: https://github.com/mwaskom/seaborn/issues/1427

    ABS_MEASUREMENTS: str = ['roi fluorescence (a.u.)', 'bg fluorescence (a.u.)', 'image mean (a.u.)', 'image mode (a.u.)', 'normalized fluorescence (dimensionless)']  # ['distance (\u03BCm)']
    BOX_PLOT_MEASUREMENTS: List[str] = ['pre-bleach fluorescence (a.u.)']  # ['relaxation time (s)', 'stress-elasticity (\u03BCm)', 'initial velocity (\u03BCm/s)']
    CORRELATION_MEASUREMENTS: List[str] = []  # ['correlation data vs. Kelvin-Voigt model']
    COLUMN_LIST_BM: List[str] = ['experimental group', 'experiment index', 'time (s)'] + ABS_MEASUREMENTS + BOX_PLOT_MEASUREMENTS+CORRELATION_MEASUREMENTS


    def name(self) -> str:
        return 'FRAP'

    def run(self, parameters: dict) -> bool:
        continue_flag: bool = True

        self._read_parameters(parameters)

        ui = TextEditDialog(self._param_str(), 'FRAP analysis')
        ui.show()

        continue_flag = ui.result()

        if continue_flag:
            try:
                parameters = eval(ui.parameters())
            except SyntaxError as err:
                print(f"Syntax error: {err}")
                return False
        if continue_flag:
            return self.batch_measure(parameters)

        else:
            return False

    def batch_measure(self, parameters: dict) -> bool:
        self._read_parameters(parameters)

        if self.analyze_flag:
            self._measure_data(parameters)

        if self.compile_data_flag:
            all_data = self._combine_measured_data()

            if self.plot_flag:
                self._plot_data(all_data)

            if self.save_results:
                data_path: str = self._save_data(all_data, parameters)
                self._save_notebook(parameters, data_path)

        self.pjs.statusbar.showMessage(
            f"Analysis results stored in {parameters.get('results_folder')}.")

        return True

    def _param_str(self) -> str:
        param_str: str = f"{{\n\t'folders': {self.folders},  # list with full paths to folders containing data subfolders.\n\t'names': {self.group_labels},  # name for experimental groups.\n\t'analyze_flag': {self.analyze_flag},  # True if data must be analyzed, False to read previous analysis results.\n\t'analysis_filename_appendix': '{self.analysis_filename_appendix}',  # appendix to add to each file name to create a new file storing the analysis results.\n\t'save_results': {self.save_results},  # True to save results to disk, False otherwise.\n\t'results_folder': '{self.results_folder}',  # path to folder where combined results should be stored.\n\t't_res': {self.t_res},  # temporal resolution in seconds.\n\t'xy_res': {self.xy_res},  # spatial resolution in microns.\n\t'index_time_zero': {self.index_time_zero},  # index of the last time point before photobleaching (e.g. if two images were acquired before photobleaching, this should be 1).\n\t'num_slices_fit': {self.num_slices_fit},  # Number of slices after index_time_zero to use for fitting. None if all available slices.\n\t'r_min': {self.r_min},  # Minimum correlation coefficient between FRAP data and exponential model to consider a good fit.\n\t'plot_flag': {self.plot_flag},  # True to generate and display plots, False otherwise.\n\t'err_style_value': '{self.err_style_value}',  # 'band' or 'bars'.\n\t'ci_value': {self.ci_value},   # confidence interval for the error (integer, 68 is the sem), or 'sd' for the standard deviation.\n\t'plot_style_value': '{self.plot_style_value}',  # 'box' for a box-whisker plot, 'violin' for a violin plot.\n\t'line_width': {self.line_width},  # width in pixels of the lines in plots.\n}}"

        return param_str

    def _read_parameters(self, parameters: dict) -> bool:
        if parameters is None or parameters is False:
            parameters = {}

        self.folders: List[str] = parameters.get('folders', PJSPlugin.DIRS_BM)
        PJSPlugin.DIRS_BM = self.folders
        self.group_labels: List[str] = parameters.get('names', PJSPlugin.GROUP_LABELS_BM)
        PJSPlugin.GROUP_LABELS_BM = self.group_labels

        self.analyze_flag: bool = parameters.get(
            'analyze_flag', PJSPlugin.ANALYZE_FLAG_BM)
        PJSPlugin.ANALYZE_FLAG_BM = self.analyze_flag
        self.analysis_filename_appendix: str = parameters.get(
            'analysis_filename_appendix', PJSPlugin.ANALYSIS_FILENAME_APPENDIX_BM)
        PJSPlugin.ANALYSIS_FILENAME_APPENDIX_BM = self.analysis_filename_appendix
        self.analysis_extension: str = parameters.get(
            'analysis_extension', PJSPlugin.ANALYSIS_EXTENSION_BM)
        PJSPlugin.ANALYSIS_EXTENSION_BM = self.analysis_extension
        # Save the analysis script in each folder in which an analysis flag is saved.
        self.save_results: bool = parameters.get(
            'save_results', PJSPlugin.SAVE_RESULTS)
        PJSPlugin.SAVE_RESULTS =  self.save_results
        # Save the analysis script in each folder in which an analysis flag is saved.
        self.results_folder: str = parameters.get(
            'results_folder', PJSPlugin.RESULTS_FOLDER)
        PJSPlugin.RESULTS_FOLDER = self.results_folder
        self.script_filename_appendix: str = parameters.get(
            'script_filename_appendix', PJSPlugin.SCRIPT_FILENAME_APPENDIX_BM)
        PJSPlugin.SCRIPT_FILENAME_APPENDIX_BM = self.script_filename_appendix
        # Time resolution in seconds.
        self.t_res: float = parameters.get('t_res', PJSPlugin.T_RES_BM)
        PJSPlugin.T_RES_BM = self.t_res
        # Spatial resolution in microns.
        self.xy_res: float = parameters.get('xy_res', PJSPlugin.XY_RES_BM)
        PJSPlugin.XY_RES_BM = self.xy_res
        # Points at the time point before photobleaching  (e.g. == 1 if two images before photobleaching).
        self.index_time_zero: int = parameters.get(
            'index_time_zero', PJSPlugin.INDEX_TIME_ZERO_BM)
        PJSPlugin.INDEX_TIME_ZERO_BM = self.index_time_zero
        # Number of slices to use for fitting. Counting from index_time_zero.
        self.num_slices_fit: Optional[int] = parameters.get('num_slices_fit', PJSPlugin.NUM_SLICES_FIT)
        # Minimum decent correlation.
        self.r_min: float = parameters.get('r_min', PJSPlugin.R_MIN)
        # ROI annotations file name.
        self.roi_annotations_filename: str = parameters.get('roi_annotations_filename', PJSPlugin.ROI_FILE_NAME)
        # Background annotations file name.
        self.bg_annotations_filename: str = parameters.get('bg_annotations_filename', PJSPlugin.BG_FILE_NAME)

        # Find out the roi, bg and image files.
        self.all_rois: List = []
        self.all_bgs: List = []
        self.all_images: List = []
        self.all_labels: List = []
        
        for ii, afolder in enumerate(self.folders):
            if afolder == '' or not os.path.isdir(afolder):
                self.pjs.statusbar.showMessage(f'{afolder} is not a folder.')
                continue

            new_annotations: List[str] = RUtils.extract_file_paths(
                afolder, [PyJAMAS.data_extension, PyJAMAS.matlab_extension])
            
            new_rois = [x for x in new_annotations if self.roi_annotations_filename in x]
            new_bgs = [x for x in new_annotations if self.bg_annotations_filename in x]

            self.all_rois.append(new_rois)
            self.all_bgs.append(new_bgs)
            self.all_labels.append([self.group_labels[ii] for x in range(len(new_rois))])

            new_images: List[str] = RUtils.extract_file_paths(afolder, PyJAMAS.image_extensions)
            self.all_images.append([x for x in new_images])

        # Generate and display plots.
        self.plot_flag: bool = parameters.get(
            'plot_flag', PJSPlugin.PLOT_FLAG_BM)
        PJSPlugin.PLOT_FLAG_BM = self.plot_flag
        self.err_style_value: str = parameters.get(
            'err_style_value', PJSPlugin.ERR_STYLE_VALUE_BM)
        PJSPlugin.ERR_STYLE_VALUE_BM = self.err_style_value
        self.plot_style_value: str = parameters.get(
            'plot_style_value', PJSPlugin.PLOT_STYLE_VALUE_BM)
        PJSPlugin.PLOT_STYLE_VALUE_BM = self.plot_style_value
        self.line_width: int = parameters.get('line_width', PJSPlugin.LINE_WIDTH_BM)
        PJSPlugin.LINE_WIDTH_BM = self.line_width
        # Read all data and compile into DataFrames.
        self.compile_data_flag: bool = PJSPlugin.COMPILE_DATA_FLAG_BM
        self.ntp: int = PJSPlugin.NTP_BM
        self.column_list: List[str] = PJSPlugin.COLUMN_LIST_BM
        self.ci_value: str = parameters.get('ci_value', PJSPlugin.CI_VALUE_BM)
        PJSPlugin.CI_VALUE_BM = self.ci_value
        self.t = numpy.nan * numpy.zeros(self.ntp)
        self.t[0:self.index_time_zero] = numpy.arange(self.index_time_zero) - self.index_time_zero
        self.t[self.index_time_zero:] = numpy.arange(self.ntp-self.index_time_zero)
        self.t *= self.t_res

        return True

    def _measure_data(self, parameters: dict) -> bool:
        # Store currently open image before we open others.
        prev_image: numpy.ndarray = self.pjs.slices.copy()
        prev_wd: str = os.getcwd()

        for theimages, therois, thebgs in zip(self.all_images, self.all_rois, self.all_bgs):
            # Look for image file and load it.
            for ii, image_file in enumerate(theimages):
                print(
                    f"Analyzing movie {ii + 1}/{len(theimages)} ... ", end="")
                
                self.pjs.io.cbLoadTimeSeries(image_file)

                file_path, full_file_name = os.path.split(image_file)
                file_name, ext = os.path.splitext(full_file_name)

                # Create analysis file path.
                full_analysis_file_name = os.path.join(
                    file_path, file_name + self.analysis_filename_appendix + self.analysis_extension)
                full_script_file_name = os.path.join(
                    file_path, file_name + self.script_filename_appendix)

                # Load ROI and bg annotation files.
                theannotations = [therois[ii], thebgs[ii]]

                for anannotation in theannotations:
                    ann_file_name, ann_extension = os.path.splitext(anannotation)
                    if ann_extension == PyJAMAS.data_extension:
                        self.pjs.io.cbLoadAnnotations(
                            [anannotation], replace=False) 
                    elif ann_extension == PyJAMAS.matlab_extension:
                        self.pjs.io.cbImportSIESTAAnnotations(
                            [anannotation], replace=False)
                    else:
                        continue

                # Find indexes of first and last slice with polylines.
                first: int = 0

                for slice in self.pjs.polylines:
                    if slice == []:
                        first += 1
                    else:
                        break

                last: int = len(self.pjs.polylines) - 1

                for slice in self.pjs.polylines[-1::-1]:
                    if slice == []:
                        last -= 1
                    else:
                        break

                # self.measure_frap_roi measures pixel values and fits the results
                self.measure_frap_roi(first, last, full_analysis_file_name)

                # Analysis script saved here so that we know where each analysis result file came from.
                if self.save_results:
                    with open(full_script_file_name, "w") as f:
                        print(
                            f"parameters = {str(parameters)}\n{PJSPlugin.BATCH_MEASURE_SCRIPT}", file=f)

                print("done!")

        # Restore GUI to its state before beginning batch analysis.
        self.pjs.io.cbLoadArray(prev_image)
        self.pjs.options.cbSetCWD(prev_wd)

        return True

    def measure_frap_roi(self, first_index: int = -1, last_index: int = -1,  filename: Optional[str] = None) -> Optional[Dict]:
        # All the parameters you need are read in _read_parameters (xy_res, t_res, index_time_zero)
        # Implement measurements here.

        theresults: Dict = {}

        if filename == '' or filename is False or filename is None or \
                first_index is False or first_index is None or last_index is False or last_index is None:
            return theresults

        if first_index > last_index:
            first_index, last_index = last_index, first_index

        filename = RUtils.set_extension(filename, '.csv')

        theslicenumbers = numpy.arange(first_index, last_index+1)

        theresults = self._do_measure(theslicenumbers)

        if  theresults is None:
            print(
                f"There is a problem measuring {os.path.dirname(filename)}, it has been skipped.")
            return None

        # If a file name was provided, save the data.
        if filename != '':
            theresults.to_csv(filename)

        else:
            with pd.option_context('display.max_columns', sys.maxsize):
                print(theresults)

        return theresults

    def _do_measure(self, slices: numpy.ndarray) -> Optional[pd.DataFrame]:
        # Returns a pandas DataFrame in which columns represent time points and rows correspond to FRAP measurements.
        # :param slices: slice indexes -start at 0-.
        # :return: data frame with the measurements, or None if there was a problem.

        row_names: List[str] = self.column_list[2:]

        rows: int = len(row_names)
        columns: int = slices.shape[0]

        final_results_df: pd.DataFrame = pd.DataFrame(
            numpy.nan * numpy.zeros((rows, columns)), columns=slices + 1, index=row_names)

        raw_df: DataFrame = self.pjs.measurements.cbMeasurePoly(slices[0]+1, slices[-1]+1, filename=-1)

        final_results_df.loc['time (s)', :] = self.t[:raw_df.shape[1]]
        final_results_df.loc['roi fluorescence (a.u.)', :] = raw_df.loc['pixel_values_interior_1', :].copy()
        final_results_df.loc['bg fluorescence (a.u.)', :] = raw_df.loc['pixel_values_interior_2', :].copy()
        final_results_df.loc['image mean (a.u.)', :] = raw_df.loc['image_mean', :].copy()
        final_results_df.loc['image mode (a.u.)', :] = raw_df.loc['image_mode', :].copy()

        theroi = final_results_df.loc['roi fluorescence (a.u.)', :].to_numpy()
        thebg = final_results_df.loc['bg fluorescence (a.u.)', :].to_numpy()
        theimmean = final_results_df.loc['image mean (a.u.)', :].to_numpy()

        thefrap = ((theroi - thebg) / (theimmean - thebg))
        prebleach = thefrap[:self.index_time_zero].mean()
        postbleach = thefrap[self.index_time_zero]
        final_results_df.loc['pre-bleach fluorescence (a.u.)', :] = prebleach
        final_results_df.loc['normalized fluorescence (dimensionless)', :] = (thefrap - postbleach) / (prebleach - postbleach)  # HERE: Now need to scale so that post-bleach is ZERO

        # Now fit the results.
        #thedistances: numpy.ndarray = final_results_df.loc['distance (\u03BCm)', :].to_numpy(
        #)
        #thedistances = (thedistances - thedistances[self.index_time_zero])
        #thetimes = self.t[slices]

        #end_fit:int = thedistances.shape[0]+1 if not self.num_slices_fit else self.index_time_zero+self.num_slices_fit+1

        #x, _ = leastsq(RUtils.residuals, (thedistances[-1], 1.0), args=(
        #    self.kelvin_voigt, thedistances[self.index_time_zero:end_fit], thetimes[self.index_time_zero:end_fit]))
        #r = numpy.corrcoef(thedistances[self.index_time_zero:end_fit], self.kelvin_voigt(
        #    thetimes[self.index_time_zero:end_fit], x))[0, 1]

        #final_results_df.loc['correlation data vs. Kelvin-Voigt model', :] = r
        #final_results_df.loc['time (s)', :] = thetimes
        #final_results_df.loc['stress-elasticity (\u03BCm)', :] = x[0] if r > self.r_min else numpy.nan
        #final_results_df.loc['relaxation time (s)',
        #                   :] = x[1] if r > self.r_min else numpy.nan

        return final_results_df

    @classmethod
    def kelvin_voigt(cls, x: numpy.ndarray, coeffs: Tuple[float, float]) -> numpy.ndarray:
        return coeffs[0] * (1. - numpy.exp(- x / coeffs[1]))

    def _combine_measured_data(self) -> pd.DataFrame:
        n_files_to_analyze = sum((len(alist) for alist in self.all_rois))

        # all_data is the DataFrame in which all the data will be compiled.
        # It contains one row per folder (i.e. annotation file) and time point.
        # Each row contains multiple columns with the values for different metrics in different folders and time points.
        all_data: pd.DataFrame = pd.DataFrame(
            numpy.nan *
            numpy.zeros((n_files_to_analyze * self.ntp,
                         len(self.column_list))),
            columns=self.column_list)

        msr_df: Optional[DataFrame] = None
        min_ind: int = -1
        max_ind: int = -1

        for jj, folder_list in enumerate(self.all_images):
            for ii, image_file in enumerate(folder_list):
                file_path, full_file_name = os.path.split(image_file)
                file_name, ext = os.path.splitext(full_file_name)

                # Create analysis file path.
                full_analysis_file_name = os.path.join(file_path,
                                                    file_name + self.analysis_filename_appendix + self.analysis_extension)

                # Load annotation file (and image if intensity measurements are happening).            
                if os.path.isfile(full_analysis_file_name):
                    msr_df = pd.read_csv(full_analysis_file_name, index_col=0)
                else:
                    continue

                # min_ind and max_ind delimit the rows in all_data that correspond to the time points for the current folder.
                min_ind = max_ind+1
                # these are row names, not indices, so loc uses ALL OF THEM (not until max_ind-1). Thus, we need to force the -1.
                max_ind = min_ind + self.ntp - 1

                # Determine both the experimental group and the experiment index within that group.
                all_data.loc[min_ind:max_ind,
                                'experimental group'] = self.all_labels[jj][ii]
                all_data.loc[min_ind:max_ind, 'experiment index'] = ii

                all_data.loc[min_ind:max_ind, 'time (s)'] = self.t

                for themetric in self.ABS_MEASUREMENTS + self.BOX_PLOT_MEASUREMENTS:
                    all_data.loc[min_ind:min_ind+msr_df.loc[themetric].size-1, themetric] = msr_df.loc[themetric].values
                
                """all_data.loc[min_ind:min_ind+msr_df.loc['distance (\u03BCm)'].size-1,
                            'distance (\u03BCm)'] = msr_df.loc['distance (\u03BCm)'].values
                all_data.loc[min_ind:min_ind +
                             msr_df.loc['correlation data vs. Kelvin-Voigt model'].size-1, 'correlation data vs. Kelvin-Voigt model'] = msr_df.loc['correlation data vs. Kelvin-Voigt model'].values
                all_data.loc[min_ind:min_ind +
                            msr_df.loc['relaxation time (s)'].size-1, 'relaxation time (s)'] = msr_df.loc['relaxation time (s)'].values
                all_data.loc[min_ind:min_ind+msr_df.loc['stress-elasticity (\u03BCm)'].size-1,
                            'stress-elasticity (\u03BCm)'] = msr_df.loc['stress-elasticity (\u03BCm)'].values
                all_data.loc[min_ind:min_ind+msr_df.loc['initial velocity (\u03BCm/s)'].size-1,
                            'initial velocity (\u03BCm/s)'] = msr_df.loc['initial velocity (\u03BCm/s)'].values"""

        return all_data

    def _plot_data(self, all_data: pd.DataFrame) -> bool:
        # We are going to plot A LOT. So we silence the warning that too many plots were opened.
        warnings.filterwarnings(
            "ignore", message="More than 20 figures have been opened.")

        self._setup_plots()

        # Mean plots comparing two groups.
        n_groups: int = len(numpy.unique(all_data['experimental group']))
        a_palette = sns.color_palette('bright',
                                      n_groups)  # The "bright" colour palette will cycle for more than 10 colours.

        # todo: outward pointing ticks, axes units.
        for a_measurement in self.ABS_MEASUREMENTS:
            plt.figure()
            ax = sns.lineplot(x='time (s)', y=a_measurement, hue='experimental group', data=all_data,
                              ci=self.ci_value,
                              err_style=self.err_style_value, lw=self.line_width, legend=False, palette=a_palette)
            ax.legend(labels=self.group_labels, frameon=False)

            if not numpy.isinf(ax.dataLim.ymax):
                ax.set_ylim([min(ax.dataLim.ymin - abs(.05 * ax.dataLim.ymin), 0),
                             ax.dataLim.ymax + abs(.05 * ax.dataLim.ymax)])

            sns.despine()
            plt.show()

        # Plot individual curves for each of the folders.
        # All in the same plot.
        for a_measurement in self.ABS_MEASUREMENTS:
            plt.figure()
            ax = sns.lineplot(x='time (s)', y=a_measurement, hue='experimental group', data=all_data, estimator=None,
                              units='experiment index', lw=self.line_width, legend='full', palette=a_palette)
            if not numpy.isinf(ax.dataLim.ymax):
                ax.set_ylim([min(ax.dataLim.ymin - abs(.05 * ax.dataLim.ymin), 0),
                             ax.dataLim.ymax + abs(.05 * ax.dataLim.ymax)])
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles=handles[1:], labels=labels[1:], frameon=False)

            sns.despine()
            plt.show()

            # Each group independently, color-coding based on experiment index within the group.
            for a_group in self.group_labels:
                thedata = all_data[all_data['experimental group'] == a_group]

                if numpy.array(thedata).size == 0:
                    continue

                n_exp: int = len(numpy.unique(
                    thedata['experiment index']).astype(int))

                plt.figure()
                ax = sns.lineplot(x='time (s)', y=a_measurement, hue='experiment index', data=thedata,
                                  estimator=None, units='experiment index', legend=False, lw=self.line_width,
                                  palette=sns.color_palette("husl",
                                                            n_exp))  # draw evenly-spaced colors in a circular color space
                if not numpy.isinf(ax.dataLim.ymax):
                    ax.set_ylim([min(ax.dataLim.ymin - abs(.05 * ax.dataLim.ymin), 0),
                                 ax.dataLim.ymax + abs(.05 * ax.dataLim.ymax)])
                ax.legend([str(x) for x in range(n_exp)],
                          frameon=False, title=a_group)
                sns.despine()
                plt.show()

        # Box plots for metrics that summarize experiments with a number each (eg. area rate constant).
        # The rate constant is the same for all the time points of a given image, so we only take the first
        # value per image.
        # sort=False is important to preserve the order of the experimental groups, so that labels in the
        # plots below are correct.
        thedata = all_data.groupby(
            ['experimental group', 'experiment index'], as_index=False, sort=False).first()

        for a_measurement in self.BOX_PLOT_MEASUREMENTS:
            plt.figure()

            if self.plot_style_value == 'box':
                # whis is the proportion of the IQR past the low and high quartiles to extend the plot whiskers.
                # Points outside this range will be identified as outliers (and error bars will ignore them).
                ax = sns.boxplot(x='experimental group', y=a_measurement, data=thedata, hue='experimental group',
                                 dodge=False,
                                 whis=100000, palette=a_palette)
            elif self.plot_style_value == 'violin':
                ax = sns.violinplot(x='experimental group', y=a_measurement, data=thedata, hue='experimental group',
                                    dodge=False)

            ax.legend(frameon=False)

            ax = sns.stripplot(x='experimental group', y=a_measurement, data=thedata, color='k', alpha=0.75, size=6,
                               dodge=False,
                               jitter=0.05)
            if not numpy.isinf(ax.dataLim.ymax):
                ax.set_ylim([min(ax.dataLim.ymin - abs(.05 * ax.dataLim.ymin), 0),
                             ax.dataLim.ymax + abs(.05 * ax.dataLim.ymax)])

            sns.despine()
            plt.show()

        return True

    def _setup_plots(self) -> bool:
        sns.set()
        sns.set_style("white")

        plt.rcParams['font.size'] = 14
        plt.rcParams['font.weight'] = 'bold'
        plt.rcParams['xtick.labelsize'] = 16
        plt.rcParams['ytick.labelsize'] = 16
        plt.rcParams['axes.labelsize'] = 18
        plt.rcParams['axes.labelweight'] = 'bold'
        plt.rcParams['legend.fontsize'] = 14
        plt.rcParams['figure.figsize'] = [8, 6]

        return True


    def _save_data(self, all_data: pd.DataFrame, parameters: dict) -> str:
        # Returns the path where the data were saved.

        # Create folder self.results_folder if it does not exist.
        if not os.path.isdir(self.results_folder):
            os.mkdir(self.results_folder)

        # Create filename.
        thenow = datetime.now()
        filename = thenow.strftime(
            f"{thenow.year:04}{thenow.month:02}{thenow.day:02}_{thenow.hour:02}{thenow.minute:02}{thenow.second:02}")

        # This ensures paths that work in both Unix and Windows.
        filepath = self.results_folder + \
            filename if self.results_folder.endswith(
                '/') else self.results_folder + '/' + filename

        # Save DataFrame to folder.
        all_data.to_csv(RUtils.set_extension(
            filepath + self.analysis_filename_appendix, self.analysis_extension))

        # Save Python script to folder.
        with open(RUtils.set_extension(filepath + self.script_filename_appendix, PJSPlugin.SCRIPT_EXTENSION_BM),
                  "w") as f:
            print(
                f"parameters = {str(parameters)}\n{PJSPlugin.BATCH_MEASURE_SCRIPT}", file=f)

        # Save all open figures.
        for index in plt.get_fignums():
            plt.figure(index)
            plt.savefig(filepath + f"_{index:03}.svg")
            plt.savefig(filepath + f"_{index:03}.png")
            plt.close()

        return filepath


    def _save_notebook(self, parameters: dict, data_path: str) -> bool:
        nb: NotebookNode = self._save_widget_notebook_setup(
            data_path, parameters)
        nb.cells.extend(self._save_widget_notebook_meanplots(parameters).cells)
        nb.cells.extend(self._save_widget_notebook_singleplots().cells)
        nb.cells.extend(self._save_widget_notebook_boxplots().cells)

        nb['metadata'].update({'language_info': {'name': 'python'}})

        fname = RUtils.set_extension(data_path, PyJAMAS.notebook_extension)

        with open(fname, 'w', encoding="utf-8") as f:
            nbf.write(nb, f)

        return True


    def _save_widget_notebook_setup(self, data_path: str, parameters: dict) -> NotebookNode:
        nb: NotebookNode = nbf.v4.new_notebook()
        nb['cells'] = []

        text = f"""# FRAP analysis notebook {data_path[data_path.rfind(os.sep)+1:]}"""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        text = """We start by importing the packages necessary to run and plot the analysis. We also create lists that define what we will be plotting."""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        code = f"import ipywidgets as widgets\n" \
               f"import matplotlib\n" \
               f"import matplotlib.pyplot as plt\n" \
               f"%matplotlib inline\n" \
               f"import numpy\n" \
               f"import pandas as pd\n" \
               f"import seaborn as sns"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        code = f"TIME_PLOTS = {self.ABS_MEASUREMENTS}\n" \
               f"BOX_PLOTS = {self.BOX_PLOT_MEASUREMENTS}"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        text = """Run the analysis (uncomment the code in this cell; otherwise see below to load analysis results from disk):"""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        # Find recoil velocity plugin index.
        plugin_index = [ind for ind, x in enumerate(self.pjs.plugin_list) if x.name() == self.name()][0]

        code = f"# import sys\n" \
               f"# sys.path.extend(['{PyJAMAS.folder.rstrip('/pyjamas')}'])\n" \
               f"# from pyjamas.pjscore import PyJAMAS\n\n" \
               f"# a = PyJAMAS()\n\n" \
               f"# parameters = {str(parameters)}\n\n" \
               f"# a.plugin_list[{plugin_index}].run(parameters)"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        text = """Or load analysis results from disk:"""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        code = f"all_data = pd.read_csv('{RUtils.set_extension(data_path + parameters.get('analysis_filename_appendix', PJSPlugin.ANALYSIS_FILENAME_APPENDIX_BM), parameters.get('analysis_extension', PJSPlugin.ANALYSIS_EXTENSION_BM))}')"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        text = """Plot results: first, set up plots."""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        code = f"sns.set()\n" \
               f"sns.set_style(\"white\")\n" \
               f"plt.rcParams['font.size'] = 14\n" \
               f"plt.rcParams['font.weight'] = 'bold'\n" \
               f"plt.rcParams['xtick.labelsize'] = 16\n" \
               f"plt.rcParams['ytick.labelsize'] = 16\n" \
               f"plt.rcParams['axes.labelsize'] = 18\n" \
               f"plt.rcParams['axes.labelweight'] = 'bold'\n" \
               f"plt.rcParams['legend.fontsize'] = 14\n" \
               f"plt.rcParams['figure.figsize'] = [8, 6]\n\n" \
               f"n_groups: int = len(numpy.unique(all_data['experimental group']))\n" \
               f"a_palette = sns.color_palette('bright', n_groups)"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        return nb

    def _save_widget_notebook_meanplots(self, parameters: dict) -> NotebookNode:
        nb: NotebookNode = nbf.v4.new_notebook()
        nb['cells'] = []

        text = f"""## Means plots comparing two groups.\n""" \
               f"""You may use *plt.savefig("file_name.ext")* after the code that creates a figure to save the figure. *ext* can be png, svg, etc ..."""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        code = f"@widgets.interact(metric=TIME_PLOTS)\n" \
               f"def mean_time_plots(metric):\n" \
               f"    ax = sns.lineplot(x='time (s)', y=metric, hue='experimental group', data=all_data, ci={parameters.get('ci_value', PJSPlugin.CI_VALUE_BM)}, err_style='{parameters.get('err_style_value', PJSPlugin.ERR_STYLE_VALUE_BM)}', lw={PJSPlugin.LINE_WIDTH_BM}, legend=False, palette=a_palette)\n" \
               f"    ax.legend(labels={self.group_labels}, frameon=False)\n" \
               f"    sns.despine()\n" \
               f"    return"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        return nb

    def _save_widget_notebook_singleplots(self) -> NotebookNode:
        nb: NotebookNode = nbf.v4.new_notebook()
        nb['cells'] = []

        text = f"""## Plot individual curves for each of the experiments.\n""" \
               f"""You may use *plt.savefig("file_name.ext")* after the code that creates a figure to save the figure. *ext* can be png, svg, etc ..."""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        code = f"@widgets.interact(metric=TIME_PLOTS)\n" \
               f"def individual_time_plots(metric):\n" \
               f"    ax = sns.lineplot(x='time (s)', y=metric, hue='experimental group', data=all_data, estimator=None, units='experiment index', lw={PJSPlugin.LINE_WIDTH_BM}, legend='full', palette=a_palette)\n" \
               f"    handles, labels = ax.get_legend_handles_labels()\n" \
               f"    ax.legend(handles=handles[1:], labels=labels[1:], frameon=False)\n" \
               f"    sns.despine()\n" \
               f"    \n" \
               f"    for a_group in {self.group_labels}:\n" \
               f"        plt.figure()\n" \
               f"        thedata = all_data[all_data['experimental group'] == a_group]\n" \
               f"        n_exp: int = len(numpy.unique(thedata['experiment index']).astype(int))\n" \
               f"        ax = sns.lineplot(x='time (s)', y=metric, hue='experiment index', data=thedata, estimator=None, units='experiment index', legend=False, lw={PJSPlugin.LINE_WIDTH_BM}, palette=sns.color_palette('husl', n_exp))\n" \
               f"        ax.legend([str(x) for x in range(n_exp)], frameon=False, title=a_group)\n" \
               f"        sns.despine()\n" \
               f"    \n" \
               f"    return"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        return nb

    def _save_widget_notebook_boxplots(self) -> NotebookNode:
        nb: NotebookNode = nbf.v4.new_notebook()
        nb['cells'] = []

        text = f"""## Box plots for summary metrics.\n""" \
               f"""You may use *plt.savefig("file_name.ext")* after the code that creates a figure to save the figure. *ext* can be png, svg, etc ..."""
        nb['cells'].append(nbf.v4.new_markdown_cell(text))

        # The rate constant is the same for all the time points of a given image, so we only take the first
        # value per image.
        # sort=False is important to preserve the order of the experimental groups, so that labels in the
        # plots below are correct.
        code = f"thedata = all_data.groupby(['experimental group', 'experiment index'], as_index=False, sort=False).first()"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        code = f"@widgets.interact(metric=BOX_PLOTS)\n" \
               f"def box_plots(metric):\n"
        if self.plot_style_value == 'box':
            code += f"    ax = sns.boxplot(x='experimental group', y=metric, data=thedata, hue='experimental group', dodge=False, whis=100000, palette=a_palette)\n"
        elif self.plot_style_value == 'violin':
            code += f"    ax = sns.violinplot(x='experimental group', y=metric, data=thedata, hue='experimental group', dodge=False)\n"

        code += f"    ax.legend(frameon=False)\n" \
                f"    ax = sns.stripplot(x='experimental group', y=metric, data=thedata, color='k', alpha=0.75, size=6, dodge=False, jitter=0.05)\n" \
                f"    sns.despine()\n" \
                f"    return"
        nb['cells'].append(nbf.v4.new_code_cell(code))

        return nb


class TextEditDialog(object):
    def __init__(self, text: str = '', title: str = ''):
        super().__init__()
        self.dialog = QtWidgets.QDialog()
        self.setupUi()
        self.textEdit.setPlainText(text)
        self.dialog.setWindowTitle(title)
        self.result_value = False

    def setupUi(self):
        self.dialog.setObjectName("Dialog")
        self.dialog.resize(800, 489)
        self.okButton = QtWidgets.QPushButton(self.dialog)
        self.okButton.setObjectName("okButton")
        self.cancelButton = QtWidgets.QPushButton(self.dialog)
        self.cancelButton.setObjectName("cancelButton")
        self.textEdit = QtWidgets.QPlainTextEdit(self.dialog)
        self.textEdit.setObjectName("textEdit")

        self.retranslateUi()
        self.okButton.clicked.connect(self.ok_button)
        self.cancelButton.clicked.connect(self.cancel_button)
        QtCore.QMetaObject.connectSlotsByName(self.dialog)

        layout = QtWidgets.QGridLayout(self.dialog)
        layout.addWidget(self.textEdit, 0, 0, 1, 2)
        layout.addWidget(self.okButton, 1, 0, QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.cancelButton, 1, 1, QtCore.Qt.AlignmentFlag.AlignCenter)
        self.dialog.setLayout(layout)
        self.okButton.setFixedSize(113, 32)
        self.cancelButton.setFixedSize(113, 32)

    def retranslateUi(self):
        _translate = QtCore.QCoreApplication.translate
        self.okButton.setText(_translate("Dialog", "Cool!"))
        self.cancelButton.setText(_translate("Dialog", "No way"))

    def show(self):
        self.dialog.exec_()
        self.dialog.show()        
        
    def ok_button(self) -> bool:
        self.dialog.close()
        self.result_value = True
        return True

    def cancel_button(self) -> bool:
        self.dialog.close()
        self.result_value = False
        return False

    def result(self) -> bool:
        return self.result_value

    def parameters(self) -> str:
        return self.textEdit.toPlainText()

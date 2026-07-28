import sys
from datetime import datetime
import os
from typing import Optional

import numpy
import pandas as pd
from pandas.core.frame import DataFrame
from scipy.optimize import leastsq

from pyjamas.pjscore import PyJAMAS
from pyjamas.rplugins.base import PJSPluginABC
from pyjamas.dialogs.texteditdialog import TextEditDialog
from pyjamas.rutils import RUtils


class PJSPlugin(PJSPluginABC):
    BATCH_MEASURE_SCRIPT: str = f"import sys\nsys.path.extend(['{PyJAMAS.folder.rstrip('/pyjamas')}'])\nfrom pyjamas.pjscore import PyJAMAS\na = PyJAMAS()\na.plugin_list[[i for i, aplugin in enumerate(a.plugin_list) if aplugin.name()=='FRAP'][0]].run(parameters)"

    DIRS_BM: list[str] = ['', '']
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
    T_RES_BM: float = 3  # Time resolution in seconds.
    XY_RES_BM: float = 16. / 60.  # Spatial resolution in microns.
    INDEX_TIME_ZERO_BM: int = 2  # index = 0 would mean that the first time point after photobleaching is the first one in the movie.
    NUM_SLICES_FIT: Optional[int] = None  # How many time points after photobleaching to use for fitting. None for all available time points.
    R_MIN: float = 0.0  # Minimum correlation to consider fitting results usable.
    GROUP_LABELS_BM: list[str] = ['group 1', 'group 2']
    ERR_STYLE_VALUE_BM: str = 'band'  # 'band' or 'bars'
    PLOT_STYLE_VALUE_BM: str = 'box'  # 'box' or 'violin' or 'strip'
    BRUSH_SIZE: int = 1  # brush size for the roi used for annotations and background calculations; this could be exposed as a parameter, or set to self.pjs.brush_size.

    ROI_FILE_NAME: str = 'annotations_fraproi'  # the roi annotation file name must contain this string (but it could be longer)
    BG_FILE_NAME: str = 'annotations_background'  # the background annotation file name must contain this string (but it could be longer)

    # Read all data and compile into DataFrames.
    COMPILE_DATA_FLAG_BM: bool = True
    NTP_BM: int = 308

    ABS_MEASUREMENTS: str = ['roi fluorescence (a.u.)', 'bg fluorescence (a.u.)', 'image mean (a.u.)', 'image mode (a.u.)', 'normalized fluorescence (dimensionless)']
    BOX_PLOT_MEASUREMENTS: list[str] = ['background-corrected pre-bleach fluorescence (a.u.)', 'background and photobleaching-corrected pre-bleach fluorescence (dimensionless)', 'mobile fraction (%)', 'half time (s)'] 
    CORRELATION_MEASUREMENTS: list[str] = ['correlation data vs. FRAP model']
    X_FEATURE_LIST_BM: list[str] = ['time (s)']  # list of columns to use as x features for plots.
    COLUMN_LIST_BM: list[str] = ['experimental group', 'experiment index', 'file name'] + X_FEATURE_LIST_BM + ABS_MEASUREMENTS + BOX_PLOT_MEASUREMENTS + CORRELATION_MEASUREMENTS

    LN_2 = 0.6931471805599453  # ln(2) defined as a constant to save some time (used to convert time constant of FRAP fit into half time).

    def name(self) -> str:
        self.x_feature_list = self.X_FEATURE_LIST_BM
        self.measurement_list = self.ABS_MEASUREMENTS
        self.box_plot_measurements = self.BOX_PLOT_MEASUREMENTS
        self.plot_style_value = self.PLOT_STYLE_VALUE_BM
        self.err_style_value = self.ERR_STYLE_VALUE_BM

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

            return self.batch_measure(parameters)
        else:
            return False

    def batch_measure(self, parameters: dict) -> bool:
        self._read_parameters(parameters)

        if self.analyze_flag:
            self._measure_data(parameters)

        if self.compile_data_flag:
            all_data = self._combine_measured_data()

            if self.save_results:
                data_path: str = self._save_data(all_data, parameters)

                # Create metric catalog.
                parameters['x_features'] = self.x_feature_list
                parameters['time_measurements'] = self.measurement_list
                parameters['box_plot_measurements'] = self.box_plot_measurements
                parameters['plot_style_value'] = self.plot_style_value
                parameters['err_style_value'] = self.err_style_value

                self.pjs.batch._generate_notebook(os.path.join(self.pjs.folder, "notebooks", "batch_measure.ipynb"), data_path, parameters)
                self.pjs.batch._generate_notebook(os.path.join(self.pjs.folder, "notebooks", "batch_measure.py"), data_path, parameters)

        self.pjs.statusbar.showMessage(
            f"Analysis results stored in {parameters.get('results_folder')}.")

        return True

    def _param_str(self) -> str:
        param_str: str = f"{{\n\t'folders': {self.folders},  # list with full paths to folders containing data subfolders.\n\t'names': {self.group_labels},  # name for experimental groups.\n\t'roi_annotations_filename': '{self.roi_annotations_filename}',  # name of file containing roi annotations for each folder.\n\t'bg_annotations_filename': '{self.bg_annotations_filename}',  # name of file containing background annotations for each folder.\n\t'analyze_flag': {self.analyze_flag},  # True if data must be analyzed, False to read previous analysis results.\n\t'analysis_filename_appendix': '{self.analysis_filename_appendix}',  # appendix to add to each file name to create a new file storing the analysis results.\n\t'save_results': {self.save_results},  # True to save results to disk, False otherwise.\n\t'results_folder': '{self.results_folder}',  # path to folder where combined results should be stored.\n\t't_res': {self.t_res},  # temporal resolution in seconds.\n\t'xy_res': {self.xy_res},  # spatial resolution in microns.\n\t'index_time_zero': {self.index_time_zero},  # index of the first time point after photobleaching (e.g. if two images were acquired before photobleaching, this should be 2).\n\t'num_slices_fit': {self.num_slices_fit},  # Number of slices after index_time_zero to use for fitting. None if all available slices.\n\t'r_min': {self.r_min},  # Minimum correlation coefficient between FRAP data and exponential model to consider a good fit.\n\t'err_style_value': '{self.err_style_value}',  # 'band' or 'bars'.\n\t'plot_style_value': '{self.plot_style_value}',  # 'box', 'violin' or 'strip'.\n}}"

        return param_str

    def _read_parameters(self, parameters: dict) -> bool:
        if parameters is None or parameters is False:
            parameters = {}

        self.folders: list[str] = parameters.get('folders', PJSPlugin.DIRS_BM)
        PJSPlugin.DIRS_BM = self.folders
        self.group_labels: list[str] = parameters.get('names', PJSPlugin.GROUP_LABELS_BM)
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
        # Points at the first time point after photobleaching  (e.g. == 2 if two images before photobleaching).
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
        self.all_rois: list = []
        self.all_bgs: list = []
        self.all_images: list = []
        self.all_labels: list = []
        
        for ii, afolder in enumerate(self.folders):
            if afolder == '' or not os.path.isdir(afolder):
                self.pjs.statusbar.showMessage(f'{afolder} is not a folder.')
                continue

            new_annotations: list[str] = RUtils.extract_file_paths(
                afolder, [PyJAMAS.data_extension, PyJAMAS.matlab_extension])
            
            new_rois = [x for x in new_annotations if self.roi_annotations_filename in x]
            new_bgs = [x for x in new_annotations if self.bg_annotations_filename in x]

            self.all_rois.append(new_rois)
            self.all_bgs.append(new_bgs)
            self.all_labels.append([self.group_labels[ii] for x in range(len(new_rois))])

            new_images: list[str] = RUtils.extract_file_paths(afolder, PyJAMAS.image_extensions)
            self.all_images.append([x for x in new_images])

        # Generate and display plots.
        self.err_style_value: str = parameters.get(
            'err_style_value', PJSPlugin.ERR_STYLE_VALUE_BM)
        PJSPlugin.ERR_STYLE_VALUE_BM = self.err_style_value
        self.plot_style_value: str = parameters.get(
            'plot_style_value', PJSPlugin.PLOT_STYLE_VALUE_BM)
        PJSPlugin.PLOT_STYLE_VALUE_BM = self.plot_style_value
        # Read all data and compile into DataFrames.
        self.compile_data_flag: bool = PJSPlugin.COMPILE_DATA_FLAG_BM
        self.ntp: int = PJSPlugin.NTP_BM
        self.column_list: list[str] = PJSPlugin.COLUMN_LIST_BM
        self.t = numpy.nan * numpy.zeros(self.ntp)
        self.t[0:self.index_time_zero] = numpy.arange(self.index_time_zero) - self.index_time_zero
        self.t[self.index_time_zero:] = numpy.arange(self.ntp-self.index_time_zero)
        self.t *= self.t_res

        return True

    def _measure_data(self, parameters: dict) -> bool:
        # Store currently open image before we open others.
        prev_image: numpy.ndarray = self.pjs.slices.copy()
        prev_wd: str = os.getcwd()
        prev_brush_sz: int = self.pjs.brush_size
        self.pjs.options.cbSetBrushSize(self.BRUSH_SIZE)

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
        self.pjs.options.cbSetBrushSize(prev_brush_sz)

        return True

    def measure_frap_roi(self, first_index: int = -1, last_index: int = -1,  filename: Optional[str] = None) -> Optional[dict]:
        # All the parameters you need are read in _read_parameters (xy_res, t_res, index_time_zero)
        # Implement measurements here.

        theresults: dict = {}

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

        row_names: list[str] = self.column_list[2:]

        rows: int = len(row_names)
        columns: int = slices.shape[0]

        final_results_df: pd.DataFrame = pd.DataFrame(
            numpy.nan * numpy.zeros((rows, columns)), columns=slices + 1, index=row_names)

        raw_df: DataFrame = self.pjs.measurements.cbMeasurePoly(slices[0]+1, slices[-1]+1, filename=-1)

        thetimes = self.t[:raw_df.shape[1]]
        final_results_df.loc['time (s)', :] = thetimes
        final_results_df.loc['roi fluorescence (a.u.)', :] = raw_df.loc['pixel_values_interior_1', :].copy()
        final_results_df.loc['bg fluorescence (a.u.)', :] = raw_df.loc['pixel_values_interior_2', :].copy()
        final_results_df.loc['image mean (a.u.)', :] = raw_df.loc['image_mean', :].copy()
        final_results_df.loc['image mode (a.u.)', :] = raw_df.loc['image_mode', :].copy()

        theroi = final_results_df.loc['roi fluorescence (a.u.)', :].to_numpy()
        thebg = final_results_df.loc['bg fluorescence (a.u.)', :].to_numpy()
        theimmean = final_results_df.loc['image mean (a.u.)', :].to_numpy()

        theroicorrected = theroi - thebg
        bgcorrected_prebleach = theroicorrected[:self.index_time_zero].mean()
        for_pbcorrection = (theroicorrected / theimmean)
        bg_pbcorrected_prebleach = for_pbcorrection[:self.index_time_zero].mean()
        thenumfrap = theroicorrected-theroicorrected[self.index_time_zero]
        thedenomfrap = theroicorrected[:self.index_time_zero].mean() - theroicorrected[self.index_time_zero]
        theimcorrected = theimmean - thebg
        themultfrap = theimcorrected[:self.index_time_zero].mean() / theimcorrected
        normfrap = (thenumfrap / thedenomfrap) * themultfrap
        
        final_results_df.loc['normalized fluorescence (dimensionless)', :] = normfrap
        final_results_df.loc['background-corrected pre-bleach fluorescence (a.u.)', :] = bgcorrected_prebleach
        final_results_df.loc['background and photobleaching-corrected pre-bleach fluorescence (dimensionless)', :] = bg_pbcorrected_prebleach
        
        
        # Now fit the results.
        end_fit: int = normfrap.shape[0]+1 if not self.num_slices_fit else self.index_time_zero+self.num_slices_fit+1
        x, _ = leastsq(RUtils.residuals, (normfrap[-1], 1.0), args=(self.frap_fit, normfrap[self.index_time_zero:end_fit], thetimes[self.index_time_zero:end_fit]))
        r = numpy.corrcoef(normfrap[self.index_time_zero:end_fit], self.frap_fit(thetimes[self.index_time_zero:end_fit], x))[0, 1]

        final_results_df.loc['correlation data vs. FRAP model', :] = r
        final_results_df.loc['mobile fraction (%)', :] = 100. * x[0] if r > self.r_min else numpy.nan
        final_results_df.loc['half time (s)', :] = x[1] * self.LN_2 if r > self.r_min else numpy.nan

        return final_results_df

    @classmethod
    def frap_fit(cls, x: numpy.ndarray, coeffs: tuple[float, float]) -> numpy.ndarray:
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
        
        # These columns store strings; keep them as object to avoid dtype warnings on assignment.
        all_data = all_data.astype({'experimental group': object, 'file name': object})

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

                all_data.loc[min_ind:max_ind, 'file name'] = full_analysis_file_name

                for themetric in self.ABS_MEASUREMENTS + self.BOX_PLOT_MEASUREMENTS + self. CORRELATION_MEASUREMENTS:
                    all_data.loc[min_ind:min_ind+msr_df.loc[themetric].size-1, themetric] = msr_df.loc[themetric].values
                
        return all_data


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

        return filepath
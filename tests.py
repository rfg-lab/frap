import sys
sys.path.append('/Users/rodrigo/src/pyjamas_dev')

from pyjamas.pjscore import PyJAMAS
from pyjamas.rplugins.base import PJSPluginABC
from pyjamas.dialogs.textdialog import TextDialog
from frap import PJSPlugin

a = PyJAMAS()
a.plugins.cbInstallPlugin('/Users/rodrigo/src/pyjamas_plugins/frap/frap.py')

a.brush_size = 1

parameters = {
    'folders': ['/Users/rodrigo/Images/AnaMaria/single_comparison/emb1', '/Users/rodrigo/Images/AnaMaria/single_comparison/emb2'],
    'analyze_flag': True,
    'analysis_filename_appendix': '_analysis',
    'analysis_extension': '.csv',
    'save_results': True,
    'results_folder': '/Users/rodrigo/Images/AnaMaria/single_comparison/results/',
    'script_filename_appendix': '_analysis_script',
    't_res': 4,
    'xy_res': 16 / (100),
    'num_slices_fit': None,
    'r_min': 0.0,
    'index_time_zero': 2,
    'plot_flag': True,
    'names': ['emb1', 'emb2'],
    'err_style_value': 'band',
    'roi_annotations_filename': 'annotations_fraproi',
    'bg_annotations_filename': 'annotations_background',
}

plugin_index = [ind for ind, x in enumerate(
    a.plugin_list) if x.name() == 'FRAP'][-1]
b = a.plugin_list[plugin_index]

## These lines essentially run b.batch_measure()------------
b._read_parameters(parameters)
b._measure_data(parameters) ## THIS WRITES A .CSV FILE IN THE CWD WHICH SHOULD NOT BE THERE.
all_data = b._combine_measured_data()
data_path: str = b._save_data(all_data, parameters)
b._save_notebook(parameters, data_path)
## ---------------------------------------------------------
#b._plot_data(b._combine_measured_data())
#b.batch_measure(parameters)
#b.run(parameters)

#a.plugin_list[plugin_index].run(parameters)
